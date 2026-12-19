"""Project paths, UTC date limits and model defaults in SI units unless noted."""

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
CHAMP_C_D = 2.5  # altitude ODE only
CHAMP_AREA = 0.7425  # m², official CHAMP frontal cross-sectional area

CHAMP_MASS = 520.0  # kg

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
    C_D = 2.2
    MASS = CHAMP_MASS
