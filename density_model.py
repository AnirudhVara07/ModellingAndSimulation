
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# ============================================================
# 1. PUBLISHED EMPIRICAL PARAMETERS
# Source: Xiong et al. (2018), CH-Therm-2018, Table 1
# ============================================================

class DensityParameters:
    def __init__(self, period):

        # Reference altitude (m)
        self.reference_altitude = 310_000

        # Constant term for correction factors
        self.constant_term = 1.0

        # ----------------------------------------------------
        # FIRST PERIOD: August 2000 - July 2005
        # ----------------------------------------------------

        if period == 1:

            # Baseline density
            self.reference_density = 7.6540e-12
            self.scale_height = 94.3487 * 1000

            # Solar activity
            self.reference_solar_flux = 144.7

            self.solar_coefficients = np.array([
                9.43396e-03,
                -2.22615e-06
            ])

            # Seasonal variation
            self.seasonal_coefficients = np.array([
                [0.209135, -0.133610, -0.002318344],
                [0.0957844, -0.0443634, 0.0325542]
            ])

            # Magnetic local time
            self.local_time_coefficients = np.array([
                [-0.278983, 0.0284595,
                 -0.00449755, -0.00969936],

                [-0.198421, 0.0430628,
                 -0.00929224, -0.00295443]
            ])

            # Geographic latitude
            self.latitude_coefficients = np.array([
                [0.109347, -0.0129948,
                 -0.00831644, -0.00359449,
                 0.000522521, -0.00110054],

                [0.0101188, 0.00234080,
                 -0.000932401, -0.00172102,
                 -0.00156578, 0.00141373]
            ])

            # Geographic longitude
            self.longitude_coefficients = np.array([
                [-0.00477705, -0.00147749,
                 0.00151963, 0.000165757],

                [-0.00566262, 0.00301145,
                 0.0000608981, 0.0000934866]
            ])

            # Geomagnetic activity
            self.reference_electric_field = 1.6

            self.geomagnetic_coefficients = np.array([
                0.0467775,
                0.000335777
            ])

        # ----------------------------------------------------
        # SECOND PERIOD: August 2004 - July 2009
        # ----------------------------------------------------

        elif period == 2:

            # Baseline density
            self.reference_density = 3.3711e-12
            self.scale_height = 79.9404 * 1000

            # Solar activity
            self.reference_solar_flux = 79.7

            self.solar_coefficients = np.array([
                0.0208690,
                -0.0000976385
            ])

            # Seasonal variation
            self.seasonal_coefficients = np.array([
                [0.131082, -0.118733, -0.0408388],
                [0.0219884, -0.0593100, -0.0137226]
            ])

            # Magnetic local time
            self.local_time_coefficients = np.array([
                [-0.277790, 0.0392145,
                 -0.000725256, 0.0152304],

                [-0.217354, 0.0459899,
                 0.00473289, 0.0123554]
            ])

            # Geographic latitude
            self.latitude_coefficients = np.array([
                [0.144814, 0.00729394,
                 -0.00645977, -0.00114291,
                 -0.000587996, 0.000219460],

                [0.0578031, -0.0182840,
                 0.0123597, -0.0122364,
                 0.00792947, -0.00642885]
            ])

            # Geographic longitude
            self.longitude_coefficients = np.array([
                [-0.00264432, -0.00263336,
                 0.00321108, -0.00180075],

                [-0.00537701, -0.00133626,
                 0.00121844, 0.0000279883]
            ])

            # Geomagnetic activity
            self.reference_electric_field = 1.1

            self.geomagnetic_coefficients = np.array([
                0.118627,
                -0.00136904
            ])

        else:
            raise ValueError("Period must be 1 or 2")


# Initialise both published parameter sets once
PARAMETERS_1 = DensityParameters(period=1)
PARAMETERS_2 = DensityParameters(period=2)


# ============================================================
# 2. SELECT COEFFICIENT SET BASED ON SIMULATION DATE
# ============================================================

def get_parameters(current_date):

    model_start = datetime(2000, 8, 1)
    overlap_start = datetime(2004, 8, 1)
    overlap_end = datetime(2005, 8, 1)
    model_end = datetime(2009, 8, 1)

    # First period only
    if model_start <= current_date < overlap_start:
        return PARAMETERS_1, None, 0.0

    # Overlapping period
    elif overlap_start <= current_date < overlap_end:

        weight = (
            (current_date - overlap_start).total_seconds()
            / (overlap_end - overlap_start).total_seconds()
        )

        return PARAMETERS_1, PARAMETERS_2, weight

    # Second period only
    elif overlap_end <= current_date < model_end:
        return PARAMETERS_2, None, 0.0

    else:
        raise ValueError(
            "Date outside CH-Therm-2018 fitting period"
        )


# ============================================================
# 3. BASELINE DENSITY (Equation 4)
# ============================================================

def baseline_density(altitude, parameters):

    density = parameters.reference_density * np.exp(
        -(altitude - parameters.reference_altitude)
        / parameters.scale_height
    )

    return density


# ============================================================
# 4. SOLAR ACTIVITY FACTOR (Equation 5)
# ============================================================

def calculate_solar_flux(
    daily_solar_flux,
    average_solar_flux
):

    P10_7 = (
        daily_solar_flux + average_solar_flux
    ) / 2

    return P10_7


def solar_factor(P10_7, parameters):

    a1, a2 = parameters.solar_coefficients

    solar_difference = (
        P10_7 - parameters.reference_solar_flux
    )

    factor = (
        1
        + a1 * solar_difference
        + a2 * solar_difference**2
    )

    return factor


# ============================================================
# 5. GENERAL HARMONIC FUNCTION
# ============================================================

def harmonic_factor(value, period, coefficients):

    harmonic_sum = 0.0

    number_of_harmonics = coefficients.shape[1]

    for k in range(1, number_of_harmonics + 1):

        alpha = 2 * np.pi * k * value / period

        harmonic_sum += (
            coefficients[0, k - 1] * np.cos(alpha)
            + coefficients[1, k - 1] * np.sin(alpha)
        )

    return 1 + harmonic_sum


# ============================================================
# 6. SEASONAL VARIATION (Equation 6)
# ============================================================

def seasonal_factor(day_of_year, parameters):

    return harmonic_factor(
        value=day_of_year,
        period=365.25,
        coefficients=parameters.seasonal_coefficients
    )


# ============================================================
# 7. MAGNETIC LOCAL TIME (Equation 7)
# ============================================================

def magnetic_local_time_factor(
    magnetic_local_time,
    parameters
):

    return harmonic_factor(
        value=magnetic_local_time,
        period=24,
        coefficients=parameters.local_time_coefficients
    )


# ============================================================
# 8. GEOGRAPHIC LATITUDE (Equation 8)
# ============================================================

def latitude_factor(latitude, parameters):

    # Latitude supplied in degrees

    return harmonic_factor(
        value=latitude,
        period=180,
        coefficients=parameters.latitude_coefficients
    )


# ============================================================
# 9. GEOGRAPHIC LONGITUDE (Equation 9)
# ============================================================

def longitude_factor(longitude, parameters):

    # Longitude supplied in degrees

    return harmonic_factor(
        value=longitude,
        period=360,
        coefficients=parameters.longitude_coefficients
    )


# ============================================================
# 10. GEOMAGNETIC ACTIVITY (Equation 10)
# ============================================================

def geomagnetic_factor(
    merging_electric_field,
    parameters
):

    m1, m2 = parameters.geomagnetic_coefficients

    electric_field_difference = (
        merging_electric_field
        - parameters.reference_electric_field
    )

    factor = (
        1
        + m1 * electric_field_difference
        + m2 * electric_field_difference**2
    )

    return factor


# ============================================================
# 11. CALCULATE DENSITY USING ONE COEFFICIENT SET
# ============================================================

def density_for_period(
    altitude,
    P10_7,
    day_of_year,
    magnetic_local_time,
    latitude,
    longitude,
    merging_electric_field,
    parameters
):

    f1 = baseline_density(
        altitude, parameters
    )

    f2 = solar_factor(
        P10_7, parameters
    )

    f3 = seasonal_factor(
        day_of_year, parameters
    )

    f4 = magnetic_local_time_factor(
        magnetic_local_time, parameters
    )

    f5 = latitude_factor(
        latitude, parameters
    )

    f6 = longitude_factor(
        longitude, parameters
    )

    f7 = geomagnetic_factor(
        merging_electric_field, parameters
    )

    factors = [f1, f2, f3, f4, f5, f6, f7]

    if any(
        not np.isfinite(factor) or factor <= 0
        for factor in factors
    ):
        raise ValueError(
            "Invalid density factor. Check model inputs."
        )

    density = f1 * f2 * f3 * f4 * f5 * f6 * f7

    return density


# ============================================================
# 12. COMPLETE ATMOSPHERIC DENSITY MODEL
# ============================================================

def atmospheric_density(
    altitude,
    current_date,
    daily_solar_flux,
    average_solar_flux,
    magnetic_local_time,
    latitude,
    longitude,
    merging_electric_field,
    apply_scaling=True
) -> float:

    """
    Calculate atmospheric density using CH-Therm-2018.

    altitude: metres
    current_date: UTC datetime (timezone-naive)
    daily_solar_flux: sfu
    average_solar_flux: 81-day average, sfu
    magnetic_local_time: hours
    latitude: geographic latitude, degrees
    longitude: geographic longitude, degrees
    merging_electric_field: weighted Em, mV/m

    Returns atmospheric density in kg/m^3.
    """

    if not 310_000 <= altitude <= 470_000:
        raise ValueError(
            "Altitude outside recommended model range"
        )

    if not -90 <= latitude <= 90:
        raise ValueError("Invalid geographic latitude")

    # Calculate day of year
    day_of_year = current_date.timetuple().tm_yday

    # Calculate solar activity index
    P10_7 = calculate_solar_flux(
        daily_solar_flux,
        average_solar_flux
    )

    # Select empirical parameters
    parameters_1, parameters_2, weight = (
        get_parameters(current_date)
    )

    # Calculate density using first applicable set
    density_1 = density_for_period(
        altitude,
        P10_7,
        day_of_year,
        magnetic_local_time,
        latitude,
        longitude,
        merging_electric_field,
        parameters_1
    )

    # Handle the overlapping calibration period
    if parameters_2 is not None:

        density_2 = density_for_period(
            altitude,
            P10_7,
            day_of_year,
            magnetic_local_time,
            latitude,
            longitude,
            merging_electric_field,
            parameters_2
        )

        density = (
            (1 - weight) * density_1
            + weight * density_2
        )

    else:
        density = density_1

    # Published absolute-density scaling adjustment
    if apply_scaling:
        density *= 1.267

    return float(density)


# ============================================================
# 13. EXAMPLE 1: DENSITY AT A SINGLE INSTANT
# ============================================================

if __name__ == "__main__":

    density = atmospheric_density(
        altitude=310_000,
        current_date=datetime(2003, 10, 29),
        daily_solar_flux=200,
        average_solar_flux=150,
        magnetic_local_time=14,
        latitude=30,
        longitude=45,
        merging_electric_field=5.0
    )

    print(f"Atmospheric density: {density:.6e} kg/m^3")


    # ========================================================
    # 14. EXAMPLE 2: ATMOSPHERIC DENSITY OVER TIME
    # ========================================================

    start_date = datetime(2003, 10, 27)

    # Illustrative data, not actual historical observations
    daily_solar_flux = [150, 160, 220, 210, 180]
    average_solar_flux = [145, 146, 147, 148, 149]

    merging_electric_field = [
        1.0, 2.0, 8.0, 5.0, 2.0
    ]

    altitude = 310_000

    dates = []
    density_history = []

    for i in range(len(daily_solar_flux)):

        current_date = start_date + timedelta(days=i)

        density = atmospheric_density(
            altitude=altitude,
            current_date=current_date,
            daily_solar_flux=daily_solar_flux[i],
            average_solar_flux=average_solar_flux[i],
            magnetic_local_time=14,
            latitude=30,
            longitude=45,
            merging_electric_field=merging_electric_field[i]
        )

        dates.append(current_date)
        density_history.append(density)

        print(
            f"{current_date.date()} | "
            f"Density: {density:.6e} kg/m^3"
        )

    # Plot atmospheric density over time
    plt.figure(figsize=(10, 5))

    plt.plot(
        dates,
        density_history,
        marker="o"
    )

    plt.xlabel("Date")
    plt.ylabel("Atmospheric density (kg/m^3)")
    plt.title("Atmospheric density at 310 km")

    plt.grid(True)
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()
