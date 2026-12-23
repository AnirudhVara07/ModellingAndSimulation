"""Project paths, UTC date limits, and model defaults (SI units unless noted)."""

import re
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_LOCAL_ARCHIVE = PROJECT_ROOT / "champ_data"
# Reuse the parent folder's raw archive automatically if it is not copied here.
DEFAULT_DATA_ROOT = _LOCAL_ARCHIVE if _LOCAL_ARCHIVE.is_dir() else PROJECT_ROOT.parent / "champ_data"
DEFAULT_PROCESSED_CSV = PROJECT_ROOT / "data" / "processed_champ_data.csv"
DEFAULT_RESULTS_CSV = PROJECT_ROOT / "outputs" / "density_results.csv"
DEFAULT_DIAGNOSTICS = PROJECT_ROOT / "outputs" / "diagnostics"
EXPLORER_SCRIPT = PROJECT_ROOT / "explorer.py"

# CH-Therm-2018 UTC fitting bounds.
MODEL_START = datetime(2000, 8, 1)
OVERLAP_START = datetime(2004, 8, 1)
OVERLAP_END = datetime(2005, 8, 1)
MODEL_END = datetime(2009, 8, 1)  # exclusive

DEFAULT_START = datetime(2002, 5, 1, 0, 0, 0)
DEFAULT_END = MODEL_END
DEFAULT_MISSION_CADENCE_SECONDS = 1800  # 30-minute cadence for multi-year runs
SHORT_WINDOW_DAYS = 14

# Density calibration and stochastic noise defaults.
DENSITY_SCALE = 1.267
DENSITY_OFFSET = 0.0  # kg/m³ additive bias offset
DEFAULT_TAU = 300.0  # s, Ornstein-Uhlenbeck correlation time
DEFAULT_SIGMA = 0.05  # stationary std dev of log-density error
DEFAULT_SEED = 6767  # non-42 default random seed for reproducible runs

# Orbital geometry and physical constants.
FINAL_ECCENTRICITY = 0.0006
INITIAL_ECCENTRICITY = 0.0028
EARTH_ROTATION = np.array([0.0, 0.0, 7.292115e-5])  # rad/s
EARTH_RADIUS = 6_371_000.0  # m
EARTH_RADIUS_KM = EARTH_RADIUS / 1000.0
EARTH_MU = 3.986004418e14  # m³/s²
EARTH_EQ_RADIUS = 6_378_137.0  # m (WGS84 equatorial radius)
EARTH_FLATTENING = 1.0 / 298.257223563  # WGS84 flattening
EARTH_J2 = 1.08262668e-3  # Earth J2 zonal harmonic
CHAMP_INCLINATION = np.deg2rad(87.2)  # rad

# CHAMP spacecraft properties.
# Effective cross-sectional area: A_eff = Cx * cos(alpha) + Cy * sin(alpha)
CHAMP_CX = 0.7425  # m², frontal cross-sectional area (Cx)
CHAMP_CY = 3.1203  # m², side cross-sectional area (Cy)
CHAMP_AREA = CHAMP_CX  # backwards-compatible alias for frontal area (Cx)
CHAMP_C_D = 2.8571
CHAMP_MASS = 520.0  # kg
CHAMP_ALTITUDE_OFFSET = 0.0  # m, global altitude bias offset (b)

# Optional UI and per-maneuver calibrated parameters.
SHOW_OPTIMIZER_CONTROLS = False
CHAMP_SEGMENT_PARAMS = [
    {"label": "Section 1", "start": "2002-05-01 00:00:00", "end": "2002-06-09 23:30:00", "c_d": 2.8244, "offset_m": -157.21, "rmse_m": 15402.945689243517, "rows": 1871},
    {"label": "Section 2", "start": "2002-06-12 00:00:00", "end": "2002-12-08 23:30:00", "c_d": 3.9515, "offset_m": 761.17, "rmse_m": 12057.40388504575, "rows": 8179},
    {"label": "Section 3", "start": "2002-12-11 00:00:00", "end": "2006-03-26 23:30:00", "c_d": 2.8391, "offset_m": 729.39, "rmse_m": 9421.494034476216, "rows": 54789},
    {"label": "Section 4", "start": "2006-03-29 00:00:00", "end": "2009-03-25 23:30:00", "c_d": 2.0714, "offset_m": -168.65, "rmse_m": 9382.460267437968, "rows": 49459},
    {"label": "Section 5", "start": "2009-03-27 00:00:00", "end": "2009-07-31 23:30:00", "c_d": 2.5298, "offset_m": 68.915, "rmse_m": 9322.141222886325, "rows": 4403},
]

# Manual CHAMP orbit-raising maneuvers: (UTC date, altitude boost in metres).
CHAMP_MANEUVERS = [
    ("2002-06-10", 13_000.0),
    ("2002-12-10", 16_000.0),
    ("2006-03-27", 18_500.0),
    ("2009-03-27", 10_000.0),
]

# Summary filter and valid CH-Therm-2018 altitude bounds.
MAX_STATISTICS_PCT_ERROR = 150.0
MIN_VALID_ALTITUDE_KM = 310.0
MAX_VALID_ALTITUDE_KM = 470.0
MIN_VALID_ALTITUDE_M = MIN_VALID_ALTITUDE_KM * 1000.0
MAX_VALID_ALTITUDE_M = MAX_VALID_ALTITUDE_KM * 1000.0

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


class CHAMP:
    """Convenience namespace for CHAMP drag parameters."""

    CX = CHAMP_CX
    CY = CHAMP_CY
    CAX = CHAMP_CX
    CAY = CHAMP_CY
    C_D = CHAMP_C_D
    MASS = CHAMP_MASS


FACTORY_DEFAULTS = {
    "DENSITY_SCALE": 1.267,
    "DENSITY_OFFSET": 0.0,
    "CHAMP_C_D": 2.5,
    "CHAMP_AREA": 0.7425,
    "CHAMP_CX": 0.7425,
    "CHAMP_CY": 3.1203,
    "CHAMP_MASS": 520.0,
    "CHAMP_ALTITUDE_OFFSET": 0.0,
    "CHAMP_SEGMENT_PARAMS": None,
    "DRAG_C_D": 2.2,
    "DRAG_CAY": 3.1203,
}

_UNSET = object()


def _replace_assignment(text: str, name: str, rendered: str, config_path: Path) -> str:
    pattern = rf"^({re.escape(name)} = )(.*?)(\s+#.*)?$"
    new_text, count = re.subn(
        pattern,
        lambda m: f"{m.group(1)}{rendered}{m.group(3) or ''}",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if count == 0:
        raise ValueError(f"Could not find {name} assignment in {config_path}")
    return new_text


def save_config_constants(
    *,
    density_scale: float | None = None,
    density_offset: float | None = None,
    champ_c_d: float | None = None,
    champ_area: float | None = None,
    champ_cx: float | None = None,
    champ_cy: float | None = None,
    champ_mass: float | None = None,
    altitude_offset: float | None = None,
    segment_params: object = _UNSET,
    drag_c_d: float | None = None,
    drag_cay: float | None = None,
) -> dict[str, object]:
    """Persist optimised constants into champ/config.py and update live module globals."""
    global DENSITY_SCALE, DENSITY_OFFSET, CHAMP_C_D, CHAMP_CX, CHAMP_CY, CHAMP_AREA
    global CHAMP_MASS, CHAMP_ALTITUDE_OFFSET, CHAMP_SEGMENT_PARAMS

    use_cx = champ_cx if champ_cx is not None else champ_area
    use_cy = champ_cy if champ_cy is not None else drag_cay

    config_path = Path(__file__)
    text = config_path.read_text(encoding="utf-8")
    updated: dict[str, object] = {}

    numeric_updates = [
        ("DENSITY_SCALE", density_scale),
        ("DENSITY_OFFSET", density_offset),
        ("CHAMP_C_D", champ_c_d),
        ("CHAMP_CX", use_cx),
        ("CHAMP_CY", use_cy),
        ("CHAMP_MASS", champ_mass),
        ("CHAMP_ALTITUDE_OFFSET", altitude_offset),
    ]
    for name, value in numeric_updates:
        if value is not None:
            formatted = format(float(value), ".5g")
            text = _replace_assignment(text, name, formatted, config_path)
            updated[name] = float(formatted)

    if drag_c_d is not None:
        formatted = format(float(drag_c_d), ".5g")
        text = _replace_assignment(text, "CHAMP_C_D", formatted, config_path)
        updated["DRAG_C_D"] = float(formatted)

    if segment_params is not _UNSET:
        text = _replace_assignment(text, "CHAMP_SEGMENT_PARAMS", repr(segment_params), config_path)
        CHAMP_SEGMENT_PARAMS = segment_params
        updated["CHAMP_SEGMENT_PARAMS"] = (
            f"{len(segment_params)} sections" if segment_params else "None"
        )

    # Sync live module globals.
    if "DENSITY_SCALE" in updated:
        DENSITY_SCALE = float(updated["DENSITY_SCALE"])
    if "DENSITY_OFFSET" in updated:
        DENSITY_OFFSET = float(updated["DENSITY_OFFSET"])
    if "CHAMP_C_D" in updated or "DRAG_C_D" in updated:
        CHAMP_C_D = float(updated.get("DRAG_C_D", updated.get("CHAMP_C_D")))
        CHAMP.C_D = CHAMP_C_D
    if "CHAMP_CX" in updated:
        CHAMP_CX = float(updated["CHAMP_CX"])
        CHAMP_AREA = CHAMP_CX
        CHAMP.CX = CHAMP.CAX = CHAMP_CX
    if "CHAMP_CY" in updated:
        CHAMP_CY = float(updated["CHAMP_CY"])
        CHAMP.CY = CHAMP.CAY = CHAMP_CY
    if "CHAMP_MASS" in updated:
        CHAMP_MASS = float(updated["CHAMP_MASS"])
        CHAMP.MASS = CHAMP_MASS
    if "CHAMP_ALTITUDE_OFFSET" in updated:
        CHAMP_ALTITUDE_OFFSET = float(updated["CHAMP_ALTITUDE_OFFSET"])

    config_path.write_text(text, encoding="utf-8")
    return updated
