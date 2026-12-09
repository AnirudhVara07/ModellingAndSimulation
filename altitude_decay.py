import numpy as np
import pandas as pd

from scipy.integrate import odeint



EARTH_RADIUS = 6371 * 10**3
EARTH_MU_E = 3.986004418e14 

def solve_altitude(position, velocity, density):


    a_drag = drag_acceleration(position, velocity, density)
    dhdt = lambda h,t: 