"""Project paths, UTC date limits and model defaults in SI units unless noted."""

import re
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "champ_data"
DEFAULT_PROCESSED_CSV = PROJECT_ROOT / "data" / "processed_champ_data.csv"
DEFAULT_RESULTS_CSV = PROJECT_ROOT / "outputs" / "density_results.csv"
DEFAULT_DIAGNOSTICS = PROJECT_ROOT / "outputs" / "diagnostics"
EXPLORER_SCRIPT = PROJECT_ROOT / "explorer.py"

MODEL_START = datetime(2000, 8, 1)
OVERLAP_START = datetime(2004, 8, 1)
OVERLAP_END = datetime(2005, 8, 1)
MODEL_END = datetime(2009, 8, 1)  # exclusive
DENSITY_SCALE = 1.267
DENSITY_OFFSET = 0.0  # kg/m³ additive bias offset
DEFAULT_TAU = 300.0  # seconds
DEFAULT_SIGMA = 0.05  # stationary standard deviation of log-density error
DEFAULT_SEED = 42
FINAL_ECCENTRICITY = 0.0006
INITIAL_ECCENTRICITY = 0.0028
EARTH_ROTATION = np.array([0, 0, 7.292115 * 10**-5])  # rad/s
DEFAULT_START = datetime(2002, 5, 1, 0, 0, 0)
DEFAULT_END = MODEL_END
DEFAULT_MISSION_CADENCE_SECONDS = 1800  # 30-minute cadence for the full 7.25-year mission
SHORT_WINDOW_DAYS = 14

DEFAULT_COMBINED_FIELDS = [
    "time",
    "alt",
    "density",
    "lat",
    "lon",
    "mlt",
    "x_km",
    "y_km",
    "z_km",
    "vx_m_s",
    "vy_m_s",
    "vz_m_s",
    "daily_solar_flux",
    "average_solar_flux",
    "merging_electric_field",
]


MAX_STATISTICS_PCT_ERROR = 150.0

# Valid CH-Therm-2018 altitude bounds (metres and kilometres).
MIN_VALID_ALTITUDE_KM = 310.0
MAX_VALID_ALTITUDE_KM = 470.0
MIN_VALID_ALTITUDE_M = MIN_VALID_ALTITUDE_KM * 1000.0
MAX_VALID_ALTITUDE_M = MAX_VALID_ALTITUDE_KM * 1000.0

EARTH_RADIUS = 6_371_000.0  # m
EARTH_MU = 3.986004418e14  # m³/s²
CHAMP_C_D = 3.3883  # altitude ODE only
CHAMP_AREA = 0.7425  # m², official CHAMP frontal cross-sectional area

CHAMP_MASS = 520.0  # kg
CHAMP_ALTITUDE_OFFSET = 0.0  # m, global altitude bias offset (b)
SHOW_OPTIMIZER_CONTROLS = False  # temporarily hide optimizer/bake/reset buttons in UI
CHAMP_SEGMENT_PARAMS = [{'label': 'Section 1', 'start': '2002-05-01 00:00:00', 'end': '2002-06-09 23:30:00', 'c_d': 3.6393, 'offset_m': -24.002, 'rmse_m': 15402.983499525959, 'rows': 1871}, {'label': 'Section 2', 'start': '2002-06-12 00:00:00', 'end': '2002-12-08 23:30:00', 'c_d': 3.8125, 'offset_m': 281.87, 'rmse_m': 12054.915989562875, 'rows': 8179}, {'label': 'Section 3', 'start': '2002-12-11 00:00:00', 'end': '2006-03-26 23:30:00', 'c_d': 2.9728, 'offset_m': -287.67, 'rmse_m': 9396.452052859018, 'rows': 54789}, {'label': 'Section 4', 'start': '2006-03-29 00:00:00', 'end': '2009-03-25 23:30:00', 'c_d': 3.5867, 'offset_m': 1355.7, 'rmse_m': 9380.81500339615, 'rows': 49459}, {'label': 'Section 5', 'start': '2009-03-27 00:00:00', 'end': '2009-07-31 23:30:00', 'c_d': 2.801, 'offset_m': 38.889, 'rmse_m': 9322.251673723296, 'rows': 4403}]  # optional per-maneuver [{label, start, end, c_d, offset_m}]

EARTH_EQ_RADIUS = 6_378_137.0  # m (WGS84 equatorial radius)
EARTH_FLATTENING = 1.0 / 298.257223563  # WGS84 flattening
EARTH_J2 = 1.08262668e-3  # Earth J2 zonal harmonic
CHAMP_INCLINATION = np.deg2rad(87.2)  # rad

# Manual CHAMP orbit-raising maneuvers: (UTC date, altitude boost in meters).

CHAMP_MANEUVERS = [
    ("2002-06-10", 13_000.0),  # June 2002 reboost
    ("2002-12-10", 16_000.0),  # Dec 2002 reboost
    ("2006-03-27", 18_500.0),  # Mar 2006 reboost (main mid-mission shift)
    ("2009-03-27", 10_000.0),  # Mar 2009 reboost
]


EARTH_RADIUS_KM = EARTH_RADIUS / 1000


class CHAMP:
    """Directional acceleration defaults. The altitude solver uses its own C_D."""

    CAX = CHAMP_AREA
    CAY = 3.1203  # m²
    C_D = 3.3883
    MASS = CHAMP_MASS


FACTORY_DEFAULTS = {
    "DENSITY_SCALE": 1.267,
    "DENSITY_OFFSET": 0.0,
    "CHAMP_C_D": 2.5,
    "CHAMP_AREA": 0.7425,
    "CHAMP_MASS": 520.0,
    "CHAMP_ALTITUDE_OFFSET": 0.0,
    "CHAMP_SEGMENT_PARAMS": None,
    "DRAG_C_D": 2.2,
    "DRAG_CAY": 3.1203,
}

_UNSET = object()


def save_config_constants(
    *,
    density_scale: float | None = None,
    density_offset: float | None = None,
    champ_c_d: float | None = None,
    champ_area: float | None = None,
    champ_mass: float | None = None,
    altitude_offset: float | None = None,
    segment_params: object = _UNSET,
    drag_c_d: float | None = None,
    drag_cay: float | None = None,
) -> dict[str, object]:
    """Persist optimised constants into champ/config.py and update live module globals."""
    global DENSITY_SCALE, DENSITY_OFFSET, CHAMP_C_D, CHAMP_AREA, CHAMP_MASS
    global CHAMP_ALTITUDE_OFFSET, CHAMP_SEGMENT_PARAMS

    config_path = Path(__file__)
    text = config_path.read_text(encoding="utf-8")
    updated: dict[str, object] = {}

    def _replace(pattern: str, value: float, name: str, fmt: str = ".5g") -> None:
        nonlocal text
        formatted = format(float(value), fmt)
        new_text, count = re.subn(
            pattern,
            lambda m: f"{m.group(1)}{formatted}{m.group(3)}",
            text,
            count=1,
            flags=re.MULTILINE,
        )
        if count == 0:
            raise ValueError(f"Could not find {name} assignment in {config_path}")
        text = new_text
        updated[name] = float(formatted)

    if density_scale is not None:
        _replace(r"^(DENSITY_SCALE = )([^\s#]+)(.*)$", density_scale, "DENSITY_SCALE")
        DENSITY_SCALE = updated["DENSITY_SCALE"]
    if density_offset is not None:
        _replace(r"^(DENSITY_OFFSET = )([^\s#]+)(.*)$", density_offset, "DENSITY_OFFSET", fmt=".5g")
        DENSITY_OFFSET = updated["DENSITY_OFFSET"]
    if champ_c_d is not None:
        _replace(r"^(CHAMP_C_D = )([^\s#]+)(.*)$", champ_c_d, "CHAMP_C_D")
        CHAMP_C_D = updated["CHAMP_C_D"]
    if champ_area is not None:
        _replace(r"^(CHAMP_AREA = )([^\s#]+)(.*)$", champ_area, "CHAMP_AREA")
        CHAMP_AREA = updated["CHAMP_AREA"]
        CHAMP.CAX = CHAMP_AREA
    if champ_mass is not None:
        _replace(r"^(CHAMP_MASS = )([^\s#]+)(.*)$", champ_mass, "CHAMP_MASS")
        CHAMP_MASS = updated["CHAMP_MASS"]
        CHAMP.MASS = CHAMP_MASS
    if altitude_offset is not None:
        _replace(
            r"^(CHAMP_ALTITUDE_OFFSET = )([^\s#]+)(.*)$",
            altitude_offset,
            "CHAMP_ALTITUDE_OFFSET",
            fmt=".5g",
        )
        CHAMP_ALTITUDE_OFFSET = updated["CHAMP_ALTITUDE_OFFSET"]
    if segment_params is not _UNSET:
        rendered = repr(segment_params)
        new_text, count = re.subn(
            r"^(CHAMP_SEGMENT_PARAMS = )(.*?)(\s+#.*)?$",
            lambda m: f"{m.group(1)}{rendered}{m.group(3) or ''}",
            text,
            count=1,
            flags=re.MULTILINE,
        )
        if count == 0:
            raise ValueError(f"Could not find CHAMP_SEGMENT_PARAMS assignment in {config_path}")
        text = new_text
        CHAMP_SEGMENT_PARAMS = segment_params
        updated["CHAMP_SEGMENT_PARAMS"] = (
            f"{len(segment_params)} sections" if segment_params else "None"
        )
    if drag_c_d is not None:
        _replace(r"^(    C_D = )([^\s#]+)(.*)$", drag_c_d, "DRAG_C_D")
        CHAMP.C_D = updated["DRAG_C_D"]
    if drag_cay is not None:
        _replace(r"^(    CAY = )([^\s#]+)(.*)$", drag_cay, "DRAG_CAY")
        CHAMP.CAY = updated["DRAG_CAY"]

    config_path.write_text(text, encoding="utf-8")
    return updated
