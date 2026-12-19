"""Regression checks using the unmodified project's seed-42 mission run."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from champ.altitude import solve_altitude
from champ.columns import TIME_COL
from champ.config import DEFAULT_PROCESSED_CSV
from champ.optimisation import optimize_cumulative_decay, optimize_drag_parameters
from champ.pipeline import run_models
from champ.simulation import compute_density_statistics


class MissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = run_models(pd.read_csv(DEFAULT_PROCESSED_CSV)).reset_index(drop=True)

    def test_mission(self):
        self.assertEqual(self.results.shape, (118701, 24))
        self.assertEqual(compute_density_statistics(self.results)["used_count"], 118263)
        expected = pd.read_csv(
            Path(__file__).with_name("baseline_samples.csv"), index_col=0, parse_dates=[TIME_COL]
        )
        pd.testing.assert_frame_equal(
            self.results.loc[expected.index], expected, check_exact=False, rtol=1e-10, atol=1e-24
        )

    def test_seed_and_duplicate_times(self):
        data = self.results.head(150)
        duplicate = pd.concat([data, data.iloc[:3]])
        t, h = solve_altitude(duplicate)
        self.assertEqual(len(t), len(data))
        np.testing.assert_array_equal(h, solve_altitude(data)[1])
        self.assertFalse(np.array_equal(h, solve_altitude(data, seed=21)[1]))

    def test_optimisers(self):
        # Reproduce original 150-row CSV input including pandas' round trip.
        from io import StringIO

        data = pd.read_csv(StringIO(self.results.head(150).to_csv(index=False)))
        for search, best in [
            (optimize_drag_parameters, 5.9157),
            (optimize_cumulative_decay, 3.2191),
        ]:
            steps = []
            result = search(data, progress_callback=lambda step, total: steps.append((step, total)))
            self.assertEqual(steps, [(i, 90) for i in range(1, 91)])
            self.assertAlmostEqual(result["best_value"], best, places=4)

    def test_invalid_tau(self):
        with self.assertRaises(ValueError):
            solve_altitude(self.results.head(10), tau=0)
