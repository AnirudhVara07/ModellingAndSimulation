import numpy as np

# Earth rotation vector

W_E = np.array([0,0,7.292115 * 10**-5]) # https://redconv.obspm.fr/content/tn36.pdf

# For champ satellite

CHAMP_CAX = 0.7425 # Front cross sectional area
CHAMP_CAY = 3.1203 # Side cross sectional area
CHAMP_C_D = 2.2 # Drag Co-efficent
CHAMP_MASS = 520 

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
    e_area = CHAMP_CAX*np.cos(alpha) + CHAMP_CAY*np.sin(alpha)
    return e_area


def drag_acceleration(position, velocity, atmopsheric_density):

    '''
    Calculate Drag acceleration (vector)

    '''
    
    v_rel = relative_velocity(position, velocity)
    c_area = effective_area(position, velocity, v_rel)
    
    a_drag = -1 * ((CHAMP_C_D * c_area) / (2*CHAMP_MASS)) * atmopsheric_density * np.linalg.norm(v_rel) * v_rel
    return a_drag

