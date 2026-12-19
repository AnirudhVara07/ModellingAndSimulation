import numpy as np
import pandas as pd

from champ.columns import FIELD_LABELS, normalize_columns
from champ.config import CHAMP, EARTH_ROTATION


def relative_velocity(position, velocity):
    """
    Return atmosphere-relative velocity (m/s) from SI position and velocity vectors.
    """

    v_rel = velocity - np.cross(EARTH_ROTATION, position)
    return v_rel


def effective_area(position, velocity, v_rel):
    """
    Return projected area (m²) for the incident airflow in the satellite frame.
    """
    # Forward unit vector of the satellite frame
    x_dir = velocity / np.linalg.norm(velocity)

    # Sideways component of the satellite's velocity through the air
    orbit_normal = np.cross(position, velocity)
    y_dir = orbit_normal / np.linalg.norm(orbit_normal)

    # Relative velocity mapped to x,y components
    v_rel_x = np.dot(v_rel, x_dir)
    v_rel_y = np.dot(v_rel, y_dir)

    # Airflow angle
    return _project_area(v_rel_x, v_rel_y, CHAMP.CAX, CHAMP.CAY)


def _project_area(v_rel_x, v_rel_y, front, side):
    alpha = np.arctan2(np.abs(v_rel_y), v_rel_x)

    # Effective cross sectional area
    return front * np.cos(alpha) + side * np.sin(alpha)


def drag_acceleration(position, velocity, atmopsheric_density):
    """
    Return acceleration (m/s²) given position (m), velocity (m/s) and density (kg/m³).
    """

    v_rel = relative_velocity(position, velocity)
    c_area = effective_area(position, velocity, v_rel)

    a_drag = (
        -1
        * ((CHAMP.C_D * c_area) / (2 * CHAMP.MASS))
        * atmopsheric_density
        * np.linalg.norm(v_rel)
        * v_rel
    )
    return a_drag


def add_drag_columns(
    data: pd.DataFrame,
    c_d: float | None = None,
    cax: float | None = None,
    cay: float | None = None,
    mass: float | None = None,
) -> pd.DataFrame:
    """Compute CHAMP observed and model-predicted drag acceleration magnitudes (m/s²)."""
    use_c_d = CHAMP.C_D if c_d is None else float(c_d)
    use_cax = CHAMP.CAX if cax is None else float(cax)
    use_cay = CHAMP.CAY if cay is None else float(cay)
    use_mass = CHAMP.MASS if mass is None else float(mass)
    output = normalize_columns(data)

    pos_cols = [FIELD_LABELS["x_km"], FIELD_LABELS["y_km"], FIELD_LABELS["z_km"]]
    vel_cols = [FIELD_LABELS["vx_m_s"], FIELD_LABELS["vy_m_s"], FIELD_LABELS["vz_m_s"]]
    if not all(col in output.columns for col in (*pos_cols, *vel_cols)):
        return output

    positions_m = (
        output[pos_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float) * 1000.0
    )
    velocities_m_s = output[vel_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    v_rel = relative_velocity(positions_m, velocities_m_s)
    vel_norm = np.linalg.norm(velocities_m_s, axis=1)
    orbit_normal = np.cross(positions_m, velocities_m_s)
    normal_norm = np.linalg.norm(orbit_normal, axis=1)
    v_rel_norm = np.linalg.norm(v_rel, axis=1)

    valid_geometry = (
        np.isfinite(positions_m).all(axis=1)
        & np.isfinite(velocities_m_s).all(axis=1)
        & (vel_norm > 0)
        & (normal_norm > 0)
    )

    c_area = np.full(len(output), np.nan, dtype=float)
    if valid_geometry.any():
        x_dir = velocities_m_s[valid_geometry] / vel_norm[valid_geometry, None]
        y_dir = orbit_normal[valid_geometry] / normal_norm[valid_geometry, None]
        v_rel_valid = v_rel[valid_geometry]
        v_rel_x = np.einsum("ij,ij->i", v_rel_valid, x_dir)
        v_rel_y = np.einsum("ij,ij->i", v_rel_valid, y_dir)
        c_area[valid_geometry] = _project_area(v_rel_x, v_rel_y, use_cax, use_cay)
    factor = (use_c_d * c_area / (2.0 * use_mass)) * (v_rel_norm**2)
    density_targets = [
        (FIELD_LABELS["density"], FIELD_LABELS["drag_accel_m_s2"]),
        (FIELD_LABELS["predicted_density"], FIELD_LABELS["predicted_drag_accel_m_s2"]),
    ]
    for density_col, drag_col in density_targets:
        if density_col in output.columns:
            rho = pd.to_numeric(output[density_col], errors="coerce").to_numpy(dtype=float)
            output[drag_col] = np.where(valid_geometry & np.isfinite(rho), factor * rho, np.nan)

    return output
