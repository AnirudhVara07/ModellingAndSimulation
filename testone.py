from __future__ import annotations

import queue
import threading
import tkinter as tk
from dataclasses import dataclass
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from scipy.integrate import solve_ivp


MU = 3.986004418e14
RE = 6378137.0
J2 = 1.08263e-3
OMEGA = 7.2921159e-5
ORBIT_ALTITUDE_DISPLAY_SCALE = 4.0


def display_orbit_positions(positions: np.ndarray) -> np.ndarray:
    """Exaggerate orbit altitude for display; simulation coordinates stay unchanged."""
    positions_km = positions / 1000.0
    radii_km = np.linalg.norm(positions_km, axis=1)
    altitudes_km = radii_km - RE / 1000.0
    display_radii_km = RE / 1000.0 + altitudes_km * ORBIT_ALTITUDE_DISPLAY_SCALE
    return positions_km * (display_radii_km / radii_km)[:, np.newaxis]


@dataclass(frozen=True)
class SimulationConfig:
    scenario: str = "Geomagnetic storm"
    initial_altitude_km: float = 400.0
    inclination_deg: float = 87.3
    start_phase_deg: float = 0.0
    simulation_days: float = 3.0
    time_step_seconds: float = 60.0
    mass_kg: float = 522.0
    area_m2: float = 1.0
    drag_coefficient: float = 2.2
    drag_enabled: bool = True
    j2_enabled: bool = True
    f107_base: float = 150.0
    f107_amplitude: float = 40.0
    ap_base: float = 4.0
    storm_ap: float = 120.0
    storm_start_hours: float = 6.0
    storm_duration_hours: float = 3.0
    scale_height_m: float = 55000.0
    reference_altitude_m: float = 400e3
    reference_density: float = 3.7e-12
    geomag_response_time: float = 3 * 3600.0


@dataclass
class SimulationResult:
    config: SimulationConfig
    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    altitudes_km: np.ndarray
    speeds_km_s: np.ndarray
    densities: np.ndarray
    drag_accelerations: np.ndarray
    ap_values: np.ndarray


def solar_flux(time_seconds: float, config: SimulationConfig) -> float:
    if config.scenario == "27-day solar cycle":
        days = time_seconds / 86400.0
        return config.f107_base + config.f107_amplitude * np.sin(
            2 * np.pi * days / 27.0
        )
    return config.f107_base


def geomagnetic_ap(time_seconds: float, config: SimulationConfig) -> float:
    if config.scenario != "Geomagnetic storm":
        return config.ap_base

    center = config.storm_start_hours * 3600.0
    width = config.storm_duration_hours * 3600.0 / 2.355
    storm = (config.storm_ap - config.ap_base) * np.exp(
        -0.5 * ((time_seconds - center) / width) ** 2
    )
    return config.ap_base + storm


def atmospheric_density(
    altitude: float,
    latitude: float,
    local_time: float,
    f107: float,
    ap_effective: float,
    config: SimulationConfig,
) -> float:
    base_density = config.reference_density * np.exp(
        (config.reference_altitude_m - altitude) / config.scale_height_m
    )
    solar_factor = np.exp(0.003 * (f107 - 150.0))
    geomag_factor = np.exp(0.012 * max(ap_effective - 4.0, 0.0))
    latitude_factor = 1.0 + 0.15 * np.sin(latitude) ** 2
    local_time_factor = 1.0 + 0.10 * np.cos(
        2 * np.pi * (local_time - 14.0) / 24.0
    )
    return (
        base_density
        * solar_factor
        * geomag_factor
        * latitude_factor
        * local_time_factor
    )


def make_initial_state(config: SimulationConfig) -> np.ndarray:
    inclination = np.radians(config.inclination_deg)
    phase = np.radians(config.start_phase_deg)
    radius = RE + config.initial_altitude_km * 1000.0
    circular_velocity = np.sqrt(MU / radius)

    position = radius * np.array(
        [
            np.cos(phase),
            np.sin(phase) * np.cos(inclination),
            np.sin(phase) * np.sin(inclination),
        ]
    )
    velocity = circular_velocity * np.array(
        [
            -np.sin(phase),
            np.cos(phase) * np.cos(inclination),
            np.cos(phase) * np.sin(inclination),
        ]
    )
    return np.concatenate((position, velocity, [config.ap_base]))


def satellite_dynamics(
    time_seconds: float,
    state: np.ndarray,
    config: SimulationConfig,
) -> np.ndarray:
    position = state[:3]
    velocity = state[3:6]
    ap_effective = state[6]
    x, y, z = position
    radius = np.linalg.norm(position)
    altitude = radius - RE

    theta = OMEGA * time_seconds
    x_fixed = np.cos(theta) * x + np.sin(theta) * y
    y_fixed = -np.sin(theta) * x + np.cos(theta) * y
    latitude = np.arcsin(np.clip(z / radius, -1.0, 1.0))
    longitude = np.arctan2(y_fixed, x_fixed)
    local_time = (
        time_seconds / 3600.0 + np.degrees(longitude) / 15.0
    ) % 24.0

    density = atmospheric_density(
        altitude,
        latitude,
        local_time,
        solar_flux(time_seconds, config),
        ap_effective,
        config,
    )

    gravity = -MU * position / radius**3
    if config.j2_enabled:
        j2_factor = 1.5 * J2 * MU * RE**2 / radius**5
        gravity += j2_factor * np.array(
            [
                x * (5 * z**2 / radius**2 - 1),
                y * (5 * z**2 / radius**2 - 1),
                z * (5 * z**2 / radius**2 - 3),
            ]
        )

    atmosphere_velocity = np.cross(np.array([0.0, 0.0, OMEGA]), position)
    relative_velocity = velocity - atmosphere_velocity
    drag_acceleration = np.zeros(3)
    if config.drag_enabled:
        drag_acceleration = (
            -0.5
            * density
            * config.drag_coefficient
            * config.area_m2
            / config.mass_kg
            * np.linalg.norm(relative_velocity)
            * relative_velocity
        )

    ap = geomagnetic_ap(time_seconds, config)
    dap_dt = (ap - ap_effective) / config.geomag_response_time
    return np.concatenate((velocity, gravity + drag_acceleration, [dap_dt]))


def simulate(config: SimulationConfig) -> SimulationResult:
    numeric_values = (
        value
        for key, value in vars(config).items()
        if key != "scenario" and not isinstance(value, bool)
    )
    if not all(np.isfinite(value) for value in numeric_values):
        raise ValueError("Simulation settings must all be finite numbers.")
    if config.scenario not in (
        "Quiet",
        "27-day solar cycle",
        "Geomagnetic storm",
    ):
        raise ValueError(f"Unknown environment scenario: {config.scenario}")
    if not 150.0 <= config.initial_altitude_km <= 2000.0:
        raise ValueError("Initial altitude must be between 150 and 2,000 km.")
    if not 0.0 <= config.inclination_deg <= 180.0:
        raise ValueError("Inclination must be between 0 and 180 degrees.")
    if not 0.0 <= config.start_phase_deg <= 360.0:
        raise ValueError("Starting phase must be between 0 and 360 degrees.")
    if config.simulation_days <= 0 or config.time_step_seconds <= 0:
        raise ValueError("Simulation duration and time step must be positive.")
    if config.simulation_days > 30 or config.time_step_seconds < 1:
        raise ValueError("Duration is limited to 30 days and output step must be at least one second.")
    if config.mass_kg <= 0 or config.area_m2 < 0 or config.drag_coefficient < 0:
        raise ValueError("Mass must be positive; area and drag coefficient cannot be negative.")
    if config.storm_duration_hours <= 0:
        raise ValueError("Storm duration must be greater than zero.")
    if config.storm_start_hours < 0 or config.storm_ap < config.ap_base:
        raise ValueError("Storm peak must be at least the quiet Ap value and start time cannot be negative.")

    total_time = config.simulation_days * 86400.0
    times = np.arange(0.0, total_time, config.time_step_seconds)
    if times.size == 0 or times[-1] < total_time:
        times = np.append(times, total_time)

    solution = solve_ivp(
        lambda t, state: satellite_dynamics(t, state, config),
        (0.0, total_time),
        make_initial_state(config),
        t_eval=times,
        method="DOP853",
        rtol=1e-9,
        atol=1e-11,
        max_step=30.0,
    )
    if not solution.success:
        raise RuntimeError(f"Simulation failed: {solution.message}")

    positions = solution.y[:3].T
    velocities = solution.y[3:6].T
    ap_values = solution.y[6]
    altitudes_km = (np.linalg.norm(positions, axis=1) - RE) / 1000.0
    speeds_km_s = np.linalg.norm(velocities, axis=1) / 1000.0
    densities = np.empty(times.size)
    drag_accelerations = np.empty(times.size)

    for index, time_seconds in enumerate(times):
        position = positions[index]
        velocity = velocities[index]
        radius = np.linalg.norm(position)
        theta = OMEGA * time_seconds
        x_fixed = np.cos(theta) * position[0] + np.sin(theta) * position[1]
        y_fixed = -np.sin(theta) * position[0] + np.cos(theta) * position[1]
        latitude = np.arcsin(np.clip(position[2] / radius, -1.0, 1.0))
        longitude = np.arctan2(y_fixed, x_fixed)
        local_time = (
            time_seconds / 3600.0 + np.degrees(longitude) / 15.0
        ) % 24.0
        density = atmospheric_density(
            radius - RE,
            latitude,
            local_time,
            solar_flux(time_seconds, config),
            ap_values[index],
            config,
        )
        relative_velocity = velocity - np.cross(
            np.array([0.0, 0.0, OMEGA]), position
        )
        drag = (
            0.5
            * density
            * config.drag_coefficient
            * config.area_m2
            / config.mass_kg
            * np.linalg.norm(relative_velocity) ** 2
            if config.drag_enabled
            else 0.0
        )
        densities[index] = density
        drag_accelerations[index] = drag

    return SimulationResult(
        config=config,
        times=times,
        positions=positions,
        velocities=velocities,
        altitudes_km=altitudes_km,
        speeds_km_s=speeds_km_s,
        densities=densities,
        drag_accelerations=drag_accelerations,
        ap_values=ap_values,
    )


class SatelliteDashboard:
    FIELD_DEFAULTS = {
        "initial_altitude_km": "400",
        "inclination_deg": "87.3",
        "start_phase_deg": "0",
        "simulation_days": "3",
        "time_step_seconds": "60",
        "storm_ap": "120",
        "storm_start_hours": "6",
        "storm_duration_hours": "3",
    }

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Satellite Orbit & Space Weather Simulator")
        self.root.geometry("1380x900")
        self.root.minsize(1000, 700)
        self.root.configure(bg="#101820")
        self.result: SimulationResult | None = None
        self.current_index = 0
        self.playing = False
        self.result_queue: queue.Queue = queue.Queue()
        self.field_vars: dict[str, tk.StringVar] = {}
        self.scenario_var = tk.StringVar(value="Geomagnetic storm")
        self.drag_var = tk.BooleanVar(value=True)
        self.j2_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Set conditions, then run the simulation.")
        self.readout_var = tk.StringVar(value="")
        self._build_layout()
        self.root.after(100, self.run_simulation)

    def _build_layout(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "TFrame", background="#101820"
        )
        style.configure(
            "Panel.TFrame", background="#17232f"
        )
        style.configure(
            "TLabel", background="#101820", foreground="#e7edf3",
            font=("Segoe UI", 10),
        )
        style.configure(
            "Panel.TLabel", background="#17232f", foreground="#e7edf3",
            font=("Segoe UI", 10),
        )
        style.configure(
            "Heading.TLabel", background="#101820", foreground="#ffffff",
            font=("Segoe UI", 17, "bold"),
        )
        style.configure(
            "Section.TLabel", background="#17232f", foreground="#6bd5e8",
            font=("Segoe UI", 10, "bold"),
        )
        style.configure(
            "TButton", font=("Segoe UI", 10, "bold"), padding=(10, 7)
        )
        style.configure(
            "TCheckbutton", background="#17232f", foreground="#e7edf3",
        )
        style.map(
            "TCheckbutton",
            background=[("active", "#17232f")],
            foreground=[("active", "#ffffff")],
        )

        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(1, weight=1)
        header = ttk.Frame(self.root, padding=(18, 14))
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Label(
            header, text="Satellite Orbit Simulator", style="Heading.TLabel"
        ).pack(side="left")
        ttk.Label(
            header, text="Explore orbit, drag and space weather",
        ).pack(side="right", padx=(0, 8))

        controls = ttk.Frame(self.root, style="Panel.TFrame", padding=14)
        controls.grid(row=1, column=0, sticky="ns", padx=(14, 8), pady=(0, 14))
        controls.columnconfigure(0, weight=1)
        self._build_controls(controls)

        display = ttk.Frame(self.root)
        display.grid(row=1, column=1, sticky="nsew", padx=(0, 14), pady=(0, 14))
        display.rowconfigure(0, weight=3)
        display.rowconfigure(1, weight=2)
        display.columnconfigure(0, weight=1)

        self.figure = Figure(figsize=(10, 7), dpi=100, facecolor="#101820")
        self.orbit_axes = self.figure.add_subplot(2, 2, 1, projection="3d")
        self.altitude_axes = self.figure.add_subplot(2, 2, 2)
        self.density_axes = self.figure.add_subplot(2, 2, 3)
        self.activity_axes = self.figure.add_subplot(2, 2, 4)
        self.figure.subplots_adjust(
            left=0.07, right=0.97, top=0.94, bottom=0.09, wspace=0.32, hspace=0.40
        )
        self._style_axes()
        self.canvas = FigureCanvasTkAgg(self.figure, master=display)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        playback = ttk.Frame(display, style="Panel.TFrame", padding=(12, 9))
        playback.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        playback.columnconfigure(0, weight=1)
        playback.rowconfigure(0, weight=1)
        self.timeline_figure = Figure(figsize=(9, 3.2), dpi=100, facecolor="#101820")
        self.timeline_axes = [
            self.timeline_figure.add_subplot(4, 1, row + 1) for row in range(4)
        ]
        self.timeline_figure.subplots_adjust(
            left=0.10, right=0.98, top=0.96, bottom=0.10, hspace=0.18
        )
        for axis in self.timeline_axes:
            axis.set_facecolor("#17232f")
            axis.tick_params(colors="#b9c5d0", labelsize=8)
            axis.grid(color="#344454", alpha=0.65)
            for spine in axis.spines.values():
                spine.set_color("#526170")
        self.timeline_canvas = FigureCanvasTkAgg(
            self.timeline_figure, master=playback
        )
        self.timeline_canvas.get_tk_widget().grid(
            row=0, column=0, columnspan=4, sticky="nsew"
        )
        self.play_button = ttk.Button(
            playback, text="▶ Play", command=self.toggle_playback, state="disabled"
        )
        self.play_button.grid(row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Label(playback, text="Simulation time").grid(
            row=1, column=1, padx=8, pady=(8, 0)
        )
        self.time_scale = tk.Scale(
            playback,
            from_=0,
            to=1,
            orient="horizontal",
            showvalue=False,
            resolution=1,
            command=self._on_scrub,
            bg="#17232f",
            fg="#e7edf3",
            troughcolor="#344454",
            highlightthickness=0,
            activebackground="#6bd5e8",
            state="disabled",
        )
        self.time_scale.grid(
            row=1, column=2, sticky="ew", padx=8, pady=(8, 0)
        )
        playback.columnconfigure(2, weight=1)
        self.time_label = ttk.Label(playback, text="--")
        self.time_label.grid(row=1, column=3, sticky="e", pady=(8, 0))
        ttk.Label(
            playback, textvariable=self.readout_var, style="Panel.TLabel"
        ).grid(row=2, column=0, columnspan=4, sticky="w", pady=(8, 0))
        ttk.Label(
            self.root, textvariable=self.status_var, anchor="w", padding=(14, 5)
        ).grid(row=2, column=0, columnspan=2, sticky="ew")

    def _build_controls(self, parent: ttk.Frame) -> None:
        ttk.Label(parent, text="SCENARIO", style="Section.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 5)
        )
        scenario = ttk.Combobox(
            parent,
            textvariable=self.scenario_var,
            values=("Quiet", "27-day solar cycle", "Geomagnetic storm"),
            state="readonly",
            width=24,
        )
        scenario.grid(row=1, column=0, sticky="ew", pady=(0, 12))

        ttk.Label(parent, text="STARTING ORBIT", style="Section.TLabel").grid(
            row=2, column=0, sticky="w", pady=(2, 5)
        )
        field_labels = (
            ("initial_altitude_km", "Altitude (km)"),
            ("inclination_deg", "Inclination (°)"),
            ("start_phase_deg", "Starting phase (°)"),
            ("simulation_days", "Duration (days)"),
            ("time_step_seconds", "Output step (seconds)"),
        )
        row = 3
        for key, label in field_labels:
            self._add_field(parent, row, key, label)
            row += 1

        ttk.Label(parent, text="SPACE WEATHER EVENT", style="Section.TLabel").grid(
            row=row, column=0, sticky="w", pady=(10, 5)
        )
        row += 1
        for key, label in (
            ("storm_ap", "Storm peak Ap"),
            ("storm_start_hours", "Storm peak time (hours)"),
            ("storm_duration_hours", "Storm duration (hours)"),
        ):
            self._add_field(parent, row, key, label)
            row += 1

        ttk.Label(parent, text="PHYSICS", style="Section.TLabel").grid(
            row=row, column=0, sticky="w", pady=(10, 4)
        )
        row += 1
        ttk.Checkbutton(
            parent, text="Atmospheric drag", variable=self.drag_var
        ).grid(row=row, column=0, sticky="w")
        row += 1
        ttk.Checkbutton(
            parent, text="Earth J2 gravity", variable=self.j2_var
        ).grid(row=row, column=0, sticky="w")
        row += 1

        actions = ttk.Frame(parent, style="Panel.TFrame")
        actions.grid(row=row, column=0, sticky="ew", pady=(14, 0))
        actions.columnconfigure(0, weight=1)
        actions.columnconfigure(1, weight=1)
        self.run_button = ttk.Button(
            actions, text="Run simulation", command=self.run_simulation
        )
        self.run_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(actions, text="Reset", command=self.reset_controls).grid(
            row=0, column=1, sticky="ew", padx=(4, 0)
        )
        ttk.Label(
            parent,
            text="Choose conditions and starting point, then run again to compare.",
            style="Panel.TLabel",
            wraplength=250,
            justify="left",
        ).grid(row=row + 1, column=0, sticky="w", pady=(12, 0))

    def _add_field(
        self, parent: ttk.Frame, row: int, key: str, label: str
    ) -> None:
        ttk.Label(parent, text=label, style="Panel.TLabel").grid(
            row=row, column=0, sticky="w", pady=2
        )
        variable = tk.StringVar(value=self.FIELD_DEFAULTS[key])
        self.field_vars[key] = variable
        ttk.Entry(parent, textvariable=variable, width=12).grid(
            row=row, column=0, sticky="e", pady=2
        )

    def _style_axes(self) -> None:
        for axis in (
            self.orbit_axes,
            self.altitude_axes,
            self.density_axes,
            self.activity_axes,
        ):
            axis.set_facecolor("#17232f")
            axis.tick_params(colors="#c4d0dc", labelsize=8)
            axis.title.set_color("#f3f6f9")
            axis.xaxis.label.set_color("#c4d0dc")
            axis.yaxis.label.set_color("#c4d0dc")
            axis.grid(color="#344454", alpha=0.65)
            for spine in axis.spines.values():
                spine.set_color("#526170")
        self.orbit_axes.set_title("3D orbit (altitude ×4 for visibility)")
        self.orbit_axes.set_xlabel("X (visual km)")
        self.orbit_axes.set_ylabel("Y (visual km)")
        self.orbit_axes.set_zlabel("Z (visual km)")
        self.altitude_axes.set_title("Orbital altitude")
        self.altitude_axes.set_xlabel("Time (hours)")
        self.altitude_axes.set_ylabel("Altitude (km)")
        self.density_axes.set_title("Atmospheric density")
        self.density_axes.set_xlabel("Time (hours)")
        self.density_axes.set_ylabel("Density (kg/m³)")
        self.density_axes.set_yscale("log")
        self.activity_axes.set_title("Storm response and drag")
        self.activity_axes.set_xlabel("Time (hours)")
        self.activity_axes.set_ylabel("Ap / drag (m/s²)")

    def _read_config(self) -> SimulationConfig:
        try:
            values = {
                key: float(variable.get())
                for key, variable in self.field_vars.items()
            }
        except ValueError as error:
            raise ValueError("All parameter fields must contain valid numbers.") from error
        if not all(np.isfinite(value) for value in values.values()):
            raise ValueError("All parameter fields must contain finite numbers.")
        return SimulationConfig(
            scenario=self.scenario_var.get(),
            drag_enabled=self.drag_var.get(),
            j2_enabled=self.j2_var.get(),
            **values,
        )

    def run_simulation(self) -> None:
        try:
            config = self._read_config()
            if config.scenario == "Geomagnetic storm" and config.storm_ap < config.ap_base:
                raise ValueError("Storm peak Ap must be at least the quiet Ap value of 4.")
            if config.storm_start_hours < 0 or config.storm_duration_hours <= 0:
                raise ValueError("Storm time must be non-negative and duration must be positive.")
            if config.simulation_days > 30:
                raise ValueError("Simulation duration is limited to 30 days.")
            if config.time_step_seconds < 1:
                raise ValueError("Output step must be at least one second.")
        except ValueError as error:
            messagebox.showerror("Invalid simulation settings", str(error), parent=self.root)
            return

        self.playing = False
        self.play_button.configure(text="▶ Play", state="disabled")
        self.time_scale.configure(state="disabled")
        self.run_button.configure(state="disabled")
        self.status_var.set("Calculating orbit…")
        threading.Thread(
            target=self._simulate_in_background,
            args=(config,),
            daemon=True,
        ).start()
        self.root.after(100, self._check_simulation)

    def _simulate_in_background(self, config: SimulationConfig) -> None:
        try:
            self.result_queue.put((simulate(config), None))
        except Exception as error:
            self.result_queue.put((None, error))

    def _check_simulation(self) -> None:
        try:
            result, error = self.result_queue.get_nowait()
        except queue.Empty:
            self.root.after(100, self._check_simulation)
            return
        self.run_button.configure(state="normal")
        if error is not None:
            self.status_var.set("Simulation failed.")
            if self.result is not None:
                self.play_button.configure(state="normal")
                self.time_scale.configure(state="normal")
            messagebox.showerror("Simulation error", str(error), parent=self.root)
            return
        self.result = result
        self.current_index = 0
        self._draw_result()
        self.time_scale.configure(to=len(result.times) - 1, state="normal")
        self.time_scale.set(0)
        self.play_button.configure(text="▶ Play", state="normal")
        self.status_var.set(
            f"Ready · {result.config.scenario} · {len(result.times):,} time points"
        )
        self._update_frame(0)

    def _draw_result(self) -> None:
        result = self.result
        if result is None:
            return
        hours = result.times / 3600.0
        for axis in (
            self.orbit_axes,
            self.altitude_axes,
            self.density_axes,
            self.activity_axes,
            *self.timeline_axes,
        ):
            axis.clear()
        if hasattr(self, "drag_axis"):
            self.drag_axis.remove()
        self._style_axes()

        earth_radius_km = RE / 1000.0
        phi = np.linspace(0, 2 * np.pi, 28)
        theta = np.linspace(0, np.pi, 18)
        earth_x = earth_radius_km * np.outer(np.cos(phi), np.sin(theta))
        earth_y = earth_radius_km * np.outer(np.sin(phi), np.sin(theta))
        earth_z = earth_radius_km * np.outer(np.ones_like(phi), np.cos(theta))
        self.orbit_axes.plot_surface(
            earth_x,
            earth_y,
            earth_z,
            color="#2878a5",
            alpha=0.78,
            linewidth=0,
            shade=True,
        )
        display_positions = display_orbit_positions(result.positions)
        self.orbit_axes.plot(
            *display_positions.T,
            color="#ffbd59",
            linewidth=1.0,
            alpha=0.55,
        )
        self.orbit_trace, = self.orbit_axes.plot(
            [], [], [], color="#ffbd59", linewidth=1.8
        )
        self.satellite_marker, = self.orbit_axes.plot(
            [], [], [], marker="o", color="#ffffff",
            markeredgecolor="#ff8066", markersize=6, linestyle="none",
        )
        radius_limit = float(np.max(np.linalg.norm(display_positions, axis=1))) + 100.0
        self.orbit_axes.set_xlim(-radius_limit, radius_limit)
        self.orbit_axes.set_ylim(-radius_limit, radius_limit)
        self.orbit_axes.set_zlim(-radius_limit, radius_limit)
        self.orbit_axes.set_box_aspect((1, 1, 1))

        self.altitude_axes.plot(hours, result.altitudes_km, color="#6bd5e8")
        self.density_axes.plot(hours, result.densities, color="#b692f6")
        self.activity_axes.plot(
            hours, result.ap_values, color="#ff8066", label="Effective Ap"
        )
        self.drag_axis = self.activity_axes.twinx()
        self.drag_axis.set_facecolor("none")
        self.drag_axis.tick_params(colors="#c4d0dc", labelsize=8)
        self.drag_axis.set_ylabel("Drag (m/s²)", color="#f4c95d")
        self.drag_axis.plot(
            hours,
            result.drag_accelerations,
            color="#f4c95d",
            alpha=0.8,
            label="Drag acceleration",
        )
        self.drag_axis.spines["right"].set_color("#526170")
        for axis in (
            self.altitude_axes,
            self.density_axes,
            self.activity_axes,
            self.drag_axis,
        ):
            axis.set_xlim(0, hours[-1])

        self.time_markers = [
            axis.axvline(0, color="#ffffff", alpha=0.7, linewidth=1)
            for axis in (
                self.altitude_axes,
                self.density_axes,
                self.activity_axes,
                self.drag_axis,
            )
        ]
        for axis, values, color in zip(
            self.timeline_axes,
            (
                result.altitudes_km,
                result.densities,
                result.drag_accelerations,
                result.ap_values,
            ),
            ("#6bd5e8", "#b692f6", "#f4c95d", "#ff8066"),
        ):
            axis.plot(
                hours, values, color=color, linewidth=1
            )
        for axis, title in zip(
            self.timeline_axes,
            ("Altitude (km)", "Density (kg/m³)", "Drag (m/s²)", "Effective Ap"),
        ):
            axis.set_ylabel(title, color="#c4d0dc", fontsize=8)
            axis.set_xlim(0, hours[-1])
        self.timeline_axes[-1].set_xlabel("Time (hours)", color="#c4d0dc", fontsize=8)
        self.timeline_axes[1].set_yscale("log")
        self.timeline_markers = [
            axis.axvline(0, color="#ffffff", alpha=0.65, linewidth=1)
            for axis in self.timeline_axes
        ]
        self.canvas.draw_idle()
        self.timeline_canvas.draw_idle()

    def _on_scrub(self, value: str) -> None:
        if self.result is not None:
            self._update_frame(int(float(value)))

    def _update_frame(self, index: int) -> None:
        result = self.result
        if result is None:
            return
        self.current_index = max(0, min(index, len(result.times) - 1))
        index = self.current_index
        display_positions = display_orbit_positions(result.positions)
        position = display_positions[index]
        self.orbit_trace.set_data_3d(
            *display_positions[: index + 1].T
        )
        self.satellite_marker.set_data_3d(
            [position[0]], [position[1]], [position[2]]
        )
        for marker in self.time_markers:
            marker.set_xdata([result.times[index] / 3600.0] * 2)
        for marker in self.timeline_markers:
            marker.set_xdata([result.times[index] / 3600.0] * 2)
        hours = result.times[index] / 3600.0
        self.time_label.configure(
            text=f"{hours:.2f} h / {result.times[-1] / 3600.0:.1f} h"
        )
        self.readout_var.set(
            f"Altitude {result.altitudes_km[index]:.2f} km    "
            f"Speed {result.speeds_km_s[index]:.3f} km/s    "
            f"Density {result.densities[index]:.2e} kg/m³    "
            f"Drag {result.drag_accelerations[index]:.2e} m/s²    "
            f"Ap {result.ap_values[index]:.1f}"
        )
        self.canvas.draw_idle()
        self.timeline_canvas.draw_idle()

    def toggle_playback(self) -> None:
        if not self.playing and self.result is not None:
            if self.current_index >= len(self.result.times) - 1:
                self.time_scale.set(0)
        self.playing = not self.playing
        self.play_button.configure(text="❚❚ Pause" if self.playing else "▶ Play")
        if self.playing:
            self._advance_playback()

    def _advance_playback(self) -> None:
        if not self.playing or self.result is None:
            return
        next_index = self.current_index + max(1, len(self.result.times) // 500)
        if next_index >= len(self.result.times):
            self.playing = False
            self.play_button.configure(text="▶ Play")
            return
        self.time_scale.set(next_index)
        self.root.after(35, self._advance_playback)

    def reset_controls(self) -> None:
        defaults = SimulationConfig()
        for key in self.FIELD_DEFAULTS:
            value = getattr(defaults, key)
            self.field_vars[key].set(str(value))
        self.scenario_var.set(defaults.scenario)
        self.drag_var.set(defaults.drag_enabled)
        self.j2_var.set(defaults.j2_enabled)


def main() -> None:
    root = tk.Tk()
    SatelliteDashboard(root)
    root.mainloop()


if __name__ == "__main__":
    main()
