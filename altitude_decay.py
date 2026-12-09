import numpy as np
import pandas as pd
from calculate_drag import *
from scipy.integrate import odeint
import matplotlib.pyplot as plt
from calculate_drag import drag_acceleration, CHAMP_C_D, EARTH_MASS



EARTH_RADIUS = 6371 * 10**3
EARTH_MU_E = 3.986004418e14 
y0 = None
t = None

def solve_altitude(position, velocity, density):


    a_drag = drag_acceleration(position, velocity, density)
    
    dhdt = lambda h,t: -1 * (CHAMP_C_D * a_drag / EARTH_MASS) * density(h,t) * np.sqrt(EARTH_MU_E * (EARTH_RADIUS + h))
    h = odeint(dhdt,y0,t)

    plt.plot(t, y)
    plt.xlabel("Time")
    plt.ylabel("Y")
    plt.show()