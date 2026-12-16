"""Tests for descriptive within-template difficulty diagnostics."""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from within_template_diagnostics import build_diagnostics


class WithinTemplateDiagnosticsTests(unittest.TestCase):
    def test_splits_template_by_recorded_generator_difficulty(self):
        data = pd.DataFrame([
            {"attempt_id": "a1", "item_family_id": "p15", "item_template_id": "p15_voxel_layers2_v1", "is_correct": True, "adaptive_context_theta": -0.8, "response_time_ms": 1200},
            {"attempt_id": "a2", "item_family_id": "p15", "item_template_id": "p15_voxel_layers2_v1", "is_correct": False, "adaptive_context_theta": -0.4, "response_time_ms": 1800},
            {"attempt_id": "a3", "item_family_id": "p15", "item_template_id": "p15_voxel_layers2_v1", "is_correct": True, "adaptive_context_theta": 0.7, "response_time_ms": 2400},
        ])
        bands, templates = build_diagnostics(data)
        self.assertEqual(set(bands["generator_difficulty_band"]), {"<=-0.5", "(-0.5,0]", ">0.5"})
        self.assertEqual(len(templates), 1)
        self.assertEqual(int(templates.iloc[0]["response_count"]), 3)
        self.assertEqual(int(templates.iloc[0]["difficulty_unique_values"]), 3)
        self.assertTrue((bands["interpretation"] == "descriptive_only_not_calibrated").all())

    def test_missing_difficulty_is_reported_not_dropped(self):
        data = pd.DataFrame([{
            "attempt_id": "a1", "item_family_id": "p1",
            "item_template_id": "p1_standard_v1", "is_correct": 1
        }])
        bands, _ = build_diagnostics(data)
        self.assertEqual(bands.iloc[0]["generator_difficulty_band"], "not_recorded")

    def test_rejects_template_family_mismatch(self):
        data = pd.DataFrame([
            {"attempt_id": "a1", "item_family_id": "p1", "item_template_id": "p2_standard_v1", "is_correct": 1},
        ])
        with self.assertRaises(ValueError):
            build_diagnostics(data)


if __name__ == "__main__":
    unittest.main()
