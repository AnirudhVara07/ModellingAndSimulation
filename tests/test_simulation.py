"""Unit tests for the simplified CHAMP modelling & simulation package."""

import unittest

import numpy as np
import pandas as pd

from champ.altitude import solve_altitude
from champ.columns import POSITION_COLS, VELOCITY_COLS
from champ.config import CHAMP_CX, CHAMP_CY, DEFAULT_PROCESSED_CSV, DEFAULT_SEED
from champ.drag import airflow_angle, effective_area
from champ.optimisation import optimize_cumulative_decay, optimize_density_constant, optimize_drag_parameters
from champ.pipeline import run_models
from champ.simulation import compute_density_statistics


class EffectiveAreaAndSeedTests(unittest.TestCase):
    def test_default_seed_is_not_42(self):
        self.assertNotEqual(DEFAULT_SEED, 42)

    def test_effective_area_formula_scalar_and_vectorized(self):
        self.assertAlmostEqual(CHAMP_CX, 0.7425, places=6)
        self.assertAlmostEqual(CHAMP_CY, 3.1203, places=6)

        # Synthetic equatorial orbit positions (m) and velocities (m/s)
        pos = np.array([[6_771_000.0, 0.0, 0.0], [0.0, 6_771_000.0, 0.0]])
        vel = np.array([[0.0, 7_600.0, 0.0], [-7_600.0, 0.0, 0.0]])

        alpha = airflow_angle(pos, vel)
        expected = CHAMP_CX * np.cos(alpha) + CHAMP_CY * np.sin(alpha)
        actual_batch = effective_area(pos, vel, cx=CHAMP_CX, cy=CHAMP_CY)
        actual_scalar = effective_area(pos[0], vel[0], cx=CHAMP_CX, cy=CHAMP_CY)

        np.testing.assert_allclose(actual_batch, expected, rtol=1e-12)
        self.assertAlmostEqual(float(actual_scalar), float(expected[0]), places=12)

    def test_altitude_uses_cy_when_orbit_vectors_present(self):
        sample = pd.read_csv(DEFAULT_PROCESSED_CSV).head(150)
        modeled = run_models(sample)
        _, h_default = solve_altitude(modeled, cx=CHAMP_CX, cy=CHAMP_CY)
        _, h_no_cy = solve_altitude(modeled, cx=CHAMP_CX, cy=0.0)
        self.assertFalse(np.allclose(h_default, h_no_cy))

        # Without position/velocity columns, solver gracefully falls back to Cx.
        stripped = modeled.drop(columns=[*POSITION_COLS, *VELOCITY_COLS])
        _, h_fallback = solve_altitude(stripped, cx=CHAMP_CX, cy=CHAMP_CY)
        _, h_fallback_no_cy = solve_altitude(stripped, cx=CHAMP_CX, cy=0.0)
        np.testing.assert_allclose(h_fallback, h_fallback_no_cy)


class MissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = run_models(pd.read_csv(DEFAULT_PROCESSED_CSV)).reset_index(drop=True)

    def test_mission_shape_and_stats(self):
        self.assertEqual(self.results.shape, (118701, 24))
        stats = compute_density_statistics(self.results)
        self.assertEqual(stats["used_count"], 118263)
        self.assertTrue(np.isfinite(stats["rmse"]))

    def test_seed_and_duplicate_times(self):
        data = self.results.head(150)
        duplicate = pd.concat([data, data.iloc[:3]])
        t, h = solve_altitude(duplicate)
        self.assertEqual(len(t), len(data))
        np.testing.assert_array_equal(h, solve_altitude(data)[1])
        self.assertFalse(np.array_equal(h, solve_altitude(data, seed=21)[1]))

    def test_optimisers(self):
        data = self.results.head(150)
        for search in (optimize_drag_parameters, optimize_cumulative_decay):
            steps = []
            result = search(data, progress_callback=lambda step, total: steps.append((step, total)))
            self.assertEqual(steps, [(i, 90) for i in range(1, 91)])
            self.assertTrue(np.isfinite(result["best_value"]))

        density_opt = optimize_density_constant(data, target="scale")
        self.assertTrue(np.isfinite(density_opt["best_value"]))

    def test_invalid_tau(self):
        with self.assertRaises(ValueError):
            solve_altitude(self.results.head(10), tau=0)


if __name__ == "__main__":
    unittest.main()
