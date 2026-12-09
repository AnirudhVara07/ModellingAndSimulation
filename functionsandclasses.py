import numpy as np
from datetime import datetime, timezone

# core classes

class Earth:

    def __init__(self):

        # physical properties
        self.mass = 5.9722e24
        self.gravitational_constant = 6.67430e-11
        self.mu = 3.986004418e14

        # WGS84 reference ellipsoid
        self.equatorial_radius = 6378137.0
        self.polar_radius = 6356752.314245

        self.flattening = 1 / 298.257223563

        self.eccentricity_sq = (
            self.flattening * (2 - self.flattening)
        )

        # earth rotation
        self.angular_velocity = 7.292115e-5
        self.rotation_period = (
            2 * np.pi / self.angular_velocity
        )

        # gravitational harmonics
        self.J2 = 1.08262668e-3

        # other constants
        self.standard_gravity = 9.80665
        self.speed_of_light = 299792458.0



class AtmosphereModel:
    pass

class Satellite:
    pass

class OrbitSimulation:
    pass


# environmental classes
class SolarModel:
    pass

class GeomagneticModel:
    pass

class StormModel:
    pass


# supporting classes
class CoordinateSystem:
    pass

class DataManager:
    pass

class Validation:
    pass

class SimulationConfig:
    pass

# Functions used by the simulation

# Orbital Dynamics
calc_gravity()
calc_gravitational_acceleration()
calc_J2()
calc_drag()
calc_atmospheric_velocity()
calc_relative_velocity()
calc_total_acceleration()


# orbital parameters
calc_orbital_velocity()
calc_orbital_period()
calc_orbital_energy()
calc_angular_momentum()
calc_orbital_elements()
calc_altitude_change()


# differential equations
orbital_differentials()


# coordinates
def calc_coordinate(latitude, longitude, altitude, utc_hours): # returns lattitude longitude and altitude
    local_time = (utc_hours + longitude / 15) % 24
    return latitude, longitude, altitude, local_time


calc_lattitude()
calc_longitude()
calc_altitude()
calc_localtime()


convert_to_geodetic()
convert_to_cartesian()


23
# time
def calc_day_of_year(date):
    return date.timetuple().tm_yday
def calc_universal_time(date):
    date = date.astimezone(timezone.utc)
    return ( date.hour + date.minute / 60 + date.second / 3600 )
def calc_julian_date(date):
    date = date.astimezone(timezone.utc)
    year = date.year
    month = date.month
    day = (date.day+ calc_universal_time(date) / 24)
    if month <= 2:
        year -= 1
        month += 12
    A = year // 100
    B = 2 - A + A // 4
    JD = (
        int(365.25 * (year + 4716))
        + int(30.6001 * (month + 1))
        + day + B - 1524.5
    )
    return JD
def calc_solar_time(date):
    return (utc_hours + longitude / 15) % 24

# atmospheric model
calc_temperature()
calc_pressure()
calc_scale_height()
calc_mean_molecular_mass()

# atmospherical composition
calc_species_density()
calc_total_density()

# atmospheric physics
calc_molecular_diffusion()
calc_thermal_diffusion()
calc_gravitational_separation()

# atmospheric variations
calc_seasonal_factor()
calc_density_variation()

# SOLAR AND GEOMAGNETIC FLUX EQUATIONS


#these ones for solar flux
f_solar()
#...
f_f107()
f_f107a()
f_solar_cycle()
f_solar_rotation()
f_solar_activity()

# solar data
f_solar_interpolation()
f_solar_flux_variation()

#these ones for geomagnetic incidices
f_geomagnetic()
#...
f_ap()
f_kp()
f_dst()

#geomagnetic activity
f_geomagnetic_activity()
f_geomagnetic_interpolation()
f_geomagnetic_response()
f_geomagnetic_variation()


#these ones for storm
f_storm_profile()

#storm modelling
f_storm_profile()
f_storm_onset()
f_storm_peak()
f_storm_recovery()
f_storm_intensity()


# numerical integration
set_initial_conditions()
calculate_time_step()
solve_differentials()
integrate_orbit()
update_simulation_state()

# simulation control
run_simulation()
pause_simulation()
reset_simulation()
save_simulation()
load_simulation()