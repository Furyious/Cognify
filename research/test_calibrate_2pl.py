"""Synthetic recovery and sample-gate tests for Cognify's pilot IRT calibrator."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_2pl import D, calibrate


class CalibrationTests(unittest.TestCase):
    def test_recovers_synthetic_two_pl_parameters(self):
        rng = np.random.default_rng(17)
        n = 2500
        latent = rng.normal(size=n)
        truth = [(0.9, -0.5), (1.3, 0.7)]
        matrix = np.column_stack([
            (rng.random(n) < expit(D * a * (latent - b))).astype(float)
            for a, b in truth
        ])
        fitted, diagnostics = calibrate(
            matrix,
            ["p1:" + "a" * 64, "p2:" + "b" * 64],
            min_n=200,
            max_iterations=300,
            tolerance=1e-4,
            quadrature_points=41,
        )
        self.assertEqual(len(fitted), 2)
        self.assertTrue(all(row["calibration_status"] == "calibrated_2pl" for row in fitted))
        for actual, expected in zip(fitted, truth):
            self.assertLess(abs(actual["difficulty_b"] - expected[1]), 0.25)
            self.assertLess(abs(actual["discrimination_a"] - expected[0]), 0.35)

    def test_under_sampled_variants_are_not_calibrated(self):
        matrix = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
        fitted, diagnostics = calibrate(
            matrix,
            ["p1:" + "a" * 64, "p2:" + "b" * 64],
            min_n=200,
            max_iterations=20,
            tolerance=1e-4,
            quadrature_points=21,
        )
        self.assertEqual(fitted, [])
        self.assertTrue(all(row["calibration_status"] == "insufficient_responses" for row in diagnostics))


if __name__ == "__main__":
    unittest.main()
