"""Synthetic recovery and sample-gate tests for Cognify's pilot IRT calibrator."""
import sys
import unittest
import tempfile
from pathlib import Path

import pandas as pd

import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_2pl import D, calibrate, load_response_matrix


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

    def test_family_grouping_collects_distinct_generated_variants(self):
        rows = []
        for attempt in range(240):
            rows.append({
                "attempt_id": f"attempt-{attempt}",
                "item_family_id": "p1",
                "item_variant_id": f"p1:{attempt:064x}",
                "is_correct": attempt % 3 != 0,
            })
            rows.append({
                "attempt_id": f"attempt-{attempt}",
                "item_family_id": "p2",
                "item_variant_id": f"p2:{attempt:064x}",
                "is_correct": attempt % 2 == 0,
            })
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "responses.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            data, item_ids, matrix = load_response_matrix(path, group_by="family")
            self.assertEqual(set(item_ids), {"p1", "p2"})
            self.assertEqual(matrix.shape, (240, 2))
            self.assertEqual(data["item_variant_id"].nunique(), 480)

    def test_template_grouping_pools_only_within_explicit_template_id(self):
        rows = []
        for attempt in range(240):
            rows.append({
                "attempt_id": f"attempt-{attempt}",
                "item_family_id": "p15",
                "item_template_id": "p15_voxel_layers2_v1",
                "item_variant_id": f"p15:{attempt:064x}",
                "is_correct": attempt % 3 != 0,
            })
            rows.append({
                "attempt_id": f"attempt-{attempt}",
                "item_family_id": "p15",
                "item_template_id": "p15_voxel_layers3_v1",
                "item_variant_id": f"p15:{attempt + 1000:064x}",
                "is_correct": attempt % 2 == 0,
            })
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "responses.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            data, item_ids, matrix = load_response_matrix(path, group_by="template")
            self.assertEqual(set(item_ids), {"p15_voxel_layers2_v1", "p15_voxel_layers3_v1"})
            self.assertEqual(matrix.shape, (240, 2))
            self.assertEqual(data["item_variant_id"].nunique(), 480)

    def test_template_grouping_rejects_unclassified_rows(self):
        rows = [{
            "attempt_id": "attempt-1",
            "item_family_id": "p1",
            "item_template_id": None,
            "item_variant_id": "p1:" + "a" * 64,
            "is_correct": True,
        }]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "responses.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_response_matrix(path, group_by="template")

    def test_exact_variant_mode_keeps_generated_variants_separate(self):
        rows = []
        for attempt in range(220):
            rows.append({
                "attempt_id": f"attempt-{attempt}",
                "item_family_id": "p1",
                "item_variant_id": f"p1:{attempt:064x}",
                "is_correct": attempt % 2 == 0,
            })
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "responses.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            data, item_ids, matrix = load_response_matrix(path, group_by="variant")
            self.assertEqual(len(item_ids), 220)
            self.assertEqual(matrix.shape, (220, 220))
            self.assertEqual(int(np.isfinite(matrix).sum()), 220)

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
