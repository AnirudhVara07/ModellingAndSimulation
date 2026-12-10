import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from atmospheric_model import atmospheric_density


# 1. Load processed data
data = pd.read_csv("data/processed_champ_data.csv")

data["timestamp"] = pd.to_datetime(
    data["timestamp"], utc=True
)

data = data.sort_values("timestamp")


# 2. Remove missing and invalid observations
required_columns = [
    "timestamp",
    "altitude",
    "latitude",
    "longitude",
    "magnetic_local_time",
    "daily_solar_flux",
    "average_solar_flux",
    "merging_electric_field",
    "observed_density"
]

data = data.dropna(subset=required_columns)

data = data[data["observed_density"] > 0]


# 3. Restrict data to the model's applicable range
data = data[
    data["altitude"].between(310_000, 470_000)
    &
    (data["timestamp"] >= "2000-08-01")
    &
    (data["timestamp"] < "2009-08-01")
].copy()


# 4. Calculate density for every observation
predicted_densities = []

for row in data.itertuples(index=False):

    density = atmospheric_density(
        altitude=row.altitude,

        current_date=row.timestamp.tz_convert(
            None
        ).to_pydatetime(),

        daily_solar_flux=row.daily_solar_flux,

        average_solar_flux=row.average_solar_flux,

        magnetic_local_time=row.magnetic_local_time,

        latitude=row.latitude,

        longitude=row.longitude,

        merging_electric_field=row.merging_electric_field
    )

    predicted_densities.append(density)


# 5. Add predictions to the original dataset
data["predicted_density"] = predicted_densities


# 6. Calculate prediction errors
data["error"] = (
    data["predicted_density"]
    - data["observed_density"]
)

data["percentage_error"] = (
    data["error"] / data["observed_density"]
) * 100


# 7. Save results
data.to_csv(
    "data/density_results.csv",
    index=False
)


# 8. Plot observed and predicted density
plt.figure(figsize=(12, 5))

plt.plot(
    data["timestamp"],
    data["observed_density"],
    label="CHAMP observations"
)

plt.plot(
    data["timestamp"],
    data["predicted_density"],
    label="Model predictions"
)

plt.xlabel("Time")
plt.ylabel("Atmospheric density (kg/m^3)")
plt.title("CHAMP Observed vs Predicted Density")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
