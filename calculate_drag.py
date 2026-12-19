import numpy as np
import pandas as pd

from champ_data_processing import FIELD_LABELS, friendly_column_name

class CHAMP:
    CAX = 0.7425 # Front cross sectional area
    CAY = 3.1203 # Side cross sectional area
    C_D = 2.2 # Drag Co-efficent

    MASS = 520 

# Earth rotation vector
W_E = np.array([0,0,7.292115 * 10**-5]) # https://redconv.obspm.fr/content/tn36.pdf

# Using position and velocity data from CHAMP dataset

def relative_velocity(position, velocity): # Vectors
    
    '''
    Calculates CHAMP velocity relative to the surrounding atmosphere
    '''

    v_rel = velocity - np.cross(W_E, position)
    return v_rel 


def effective_area(position, velocity, v_rel):

    '''
    Calculates effective cross-sectional area of the CHAMP
    with respect the angle of wind direction hitting it
    '''
    # Forward unit vector of the satellite frame
    x_dir = velocity / np.linalg.norm(velocity)
   
    # Sideways component of the satellite's velocity through the air 
    orbit_normal = np.cross(position, velocity)
    y_dir = orbit_normal / np.linalg.norm(orbit_normal)

    # Relative velocity mapped to x,y components
    v_rel_x = np.dot(v_rel, x_dir)
    v_rel_y = np.dot(v_rel, y_dir)

    # Airflow angle
    alpha = np.arctan2(abs(v_rel_y), v_rel_x)

    # Effective cross sectional area
    e_area = CHAMP.CAX*np.cos(alpha) + CHAMP.CAY*np.sin(alpha)
    return e_area


def drag_acceleration(position, velocity, atmopsheric_density):

    '''
    Calculate Drag acceleration (vector)
    '''
    
    v_rel = relative_velocity(position, velocity)
    c_area = effective_area(position, velocity, v_rel)
    
    a_drag = -1 * ((CHAMP.C_D * c_area) / (2*CHAMP.MASS)) * atmopsheric_density * np.linalg.norm(v_rel) * v_rel
    print(a_drag)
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
    output = data.rename(columns={col: friendly_column_name(col) for col in data.columns}).copy()

    pos_cols = [FIELD_LABELS["x_km"], FIELD_LABELS["y_km"], FIELD_LABELS["z_km"]]
    vel_cols = [FIELD_LABELS["vx_m_s"], FIELD_LABELS["vy_m_s"], FIELD_LABELS["vz_m_s"]]
    if not all(col in output.columns for col in (*pos_cols, *vel_cols)):
        return output

    positions_m = output[pos_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float) * 1000.0
    velocities_m_s = output[vel_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    v_rel = velocities_m_s - np.cross(W_E, positions_m)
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
        alpha = np.arctan2(np.abs(v_rel_y), v_rel_x)
        c_area[valid_geometry] = use_cax * np.cos(alpha) + use_cay * np.sin(alpha)

    factor = (use_c_d * c_area / (2.0 * use_mass)) * (v_rel_norm ** 2)
    print(factor)
    density_targets = [
        (FIELD_LABELS["density"], FIELD_LABELS["drag_accel_m_s2"]),
        (FIELD_LABELS["predicted_density"], FIELD_LABELS["predicted_drag_accel_m_s2"]),
    ]
    for density_col, drag_col in density_targets:
        if density_col in output.columns:
            rho = pd.to_numeric(output[density_col], errors="coerce").to_numpy(dtype=float)
            output[drag_col] = np.where(valid_geometry & np.isfinite(rho), factor * rho, np.nan)

    return output


