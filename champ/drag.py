"""Atmospheric drag acceleration and effective cross-sectional area helpers.

Effective area in the satellite body frame:
    A_eff(alpha) = Cx * cos(alpha) + Cy * sin(alpha)
where:
    Cx = 0.7425 m² (frontal area)
    Cy = 3.1203 m² (side area)
    alpha = atan2(|v_rel_y|, v_rel_x) (airflow angle relative to velocity axis)
"""

import numpy as np
import pandas as pd

from champ.columns import FIELD_LABELS, POSITION_COLS, VELOCITY_COLS, normalize_columns
from champ.config import CHAMP, CHAMP_CX, CHAMP_CY, EARTH_ROTATION


def relative_velocity(position, velocity):
    """Return atmosphere-relative velocity (m/s) for 1D or 2D (N, 3) SI vectors."""
    pos = np.asarray(position, dtype=float)
    vel = np.asarray(velocity, dtype=float)
    return vel - np.cross(EARTH_ROTATION, pos)


def airflow_angle(position, velocity, v_rel=None):
    """Return airflow angle alpha (rad) for 1D (3,) or 2D (N, 3) SI vectors."""
    pos = np.asarray(position, dtype=float)
    vel = np.asarray(velocity, dtype=float)
    v_air = relative_velocity(pos, vel) if v_rel is None else np.asarray(v_rel, dtype=float)

    x_dir = vel / np.linalg.norm(vel, axis=-1, keepdims=True)
    orbit_normal = np.cross(pos, vel)
    y_dir = orbit_normal / np.linalg.norm(orbit_normal, axis=-1, keepdims=True)

    v_rel_x = np.sum(v_air * x_dir, axis=-1)
    v_rel_y = np.sum(v_air * y_dir, axis=-1)
    return np.arctan2(np.abs(v_rel_y), v_rel_x)


def effective_area(position, velocity, v_rel=None, cx: float = CHAMP_CX, cy: float = CHAMP_CY):
    """Return projected area A_eff = Cx * cos(alpha) + Cy * sin(alpha) in m²."""
    alpha = airflow_angle(position, velocity, v_rel=v_rel)
    return cx * np.cos(alpha) + cy * np.sin(alpha)


def effective_area_components(data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (cos_alpha, sin_alpha, valid_geometry) arrays from a DataFrame.

    When orbit position/velocity columns are missing or invalid for a row,
    cos_alpha defaults to 1.0 and sin_alpha to 0.0 so A_eff falls back to Cx.
    """
    n = len(data)
    cos_alpha = np.ones(n, dtype=float)
    sin_alpha = np.zeros(n, dtype=float)
    valid_geometry = np.zeros(n, dtype=bool)

    if not all(col in data.columns for col in (*POSITION_COLS, *VELOCITY_COLS)):
        return cos_alpha, sin_alpha, valid_geometry

    positions_m = data[list(POSITION_COLS)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float) * 1000.0
    velocities_m_s = data[list(VELOCITY_COLS)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    vel_norm = np.linalg.norm(velocities_m_s, axis=1)
    normal_norm = np.linalg.norm(np.cross(positions_m, velocities_m_s), axis=1)
    valid_geometry = (
        np.isfinite(positions_m).all(axis=1)
        & np.isfinite(velocities_m_s).all(axis=1)
        & (vel_norm > 0.0)
        & (normal_norm > 0.0)
    )
    if np.any(valid_geometry):
        alpha = airflow_angle(positions_m[valid_geometry], velocities_m_s[valid_geometry])
        cos_alpha[valid_geometry] = np.cos(alpha)
        sin_alpha[valid_geometry] = np.sin(alpha)

    return cos_alpha, sin_alpha, valid_geometry


def effective_area_for_dataframe(
    data: pd.DataFrame,
    cx: float = CHAMP_CX,
    cy: float = CHAMP_CY,
) -> np.ndarray:
    """Return per-row effective cross-sectional area A_eff = Cx * cos(alpha) + Cy * sin(alpha)."""
    cos_alpha, sin_alpha, _ = effective_area_components(data)
    return float(cx) * cos_alpha + float(cy) * sin_alpha


def drag_acceleration(
    position,
    velocity,
    atmospheric_density,
    *,
    c_d: float = CHAMP.C_D,
    cx: float = CHAMP_CX,
    cy: float = CHAMP_CY,
    mass: float = CHAMP.MASS,
):
    """Return drag acceleration vector (m/s²) given position (m), velocity (m/s), density (kg/m³)."""
    v_rel = relative_velocity(position, velocity)
    area = effective_area(position, velocity, v_rel=v_rel, cx=cx, cy=cy)
    return -((c_d * area) / (2.0 * mass)) * atmospheric_density * np.linalg.norm(v_rel, axis=-1, keepdims=True) * v_rel


def add_drag_columns(
    data: pd.DataFrame,
    c_d: float | None = None,
    cx: float | None = None,
    cy: float | None = None,
    mass: float | None = None,
    *,
    cax: float | None = None,
    cay: float | None = None,
) -> pd.DataFrame:
    """Compute observed- and predicted-density drag acceleration magnitudes (m/s²)."""
    use_c_d = CHAMP.C_D if c_d is None else float(c_d)
    use_cx = CHAMP.CX if (cx is None and cax is None) else float(cx if cx is not None else cax)
    use_cy = CHAMP.CY if (cy is None and cay is None) else float(cy if cy is not None else cay)
    use_mass = CHAMP.MASS if mass is None else float(mass)

    output = normalize_columns(data)
    if not all(col in output.columns for col in (*POSITION_COLS, *VELOCITY_COLS)):
        return output

    positions_m = output[list(POSITION_COLS)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float) * 1000.0
    velocities_m_s = output[list(VELOCITY_COLS)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    v_rel = relative_velocity(positions_m, velocities_m_s)
    v_rel_norm = np.linalg.norm(v_rel, axis=1)

    cos_alpha, sin_alpha, valid_geometry = effective_area_components(output)
    a_eff = use_cx * cos_alpha + use_cy * sin_alpha
    factor = (use_c_d * a_eff / (2.0 * use_mass)) * (v_rel_norm**2)

    density_targets = (
        (FIELD_LABELS["density"], FIELD_LABELS["drag_accel_m_s2"]),
        (FIELD_LABELS["predicted_density"], FIELD_LABELS["predicted_drag_accel_m_s2"]),
    )
    for density_col, drag_col in density_targets:
        if density_col in output.columns:
            rho = pd.to_numeric(output[density_col], errors="coerce").to_numpy(dtype=float)
            output[drag_col] = np.where(valid_geometry & np.isfinite(rho), factor * rho, np.nan)

    return output
