"""Unit tests for the read-only P0--P3 validation report."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from validation_report import (
    EXACT_KM_TOLERANCE,
    _exact_km,
    _normalize_stop_id,
    _phase_bin_performance,
    _select_nyc_windows,
    _validate_aligned_routes,
)


class ValidationReportTest(unittest.TestCase):
    def test_exact_km_threshold_accepts_only_predeclared_window(self) -> None:
        self.assertEqual(_exact_km(5.0 - EXACT_KM_TOLERANCE), 5.0)
        self.assertEqual(_exact_km(10.0 + EXACT_KM_TOLERANCE), 10.0)
        self.assertTrue(pd.isna(_exact_km(5.0 + EXACT_KM_TOLERANCE + 0.001)))
        self.assertTrue(pd.isna(_exact_km(10.6)))

    def test_stop_id_normalization_keeps_alphanumeric_ids(self) -> None:
        self.assertEqual(_normalize_stop_id("701S"), "701")
        self.assertEqual(_normalize_stop_id("M01"), "M01")

    def test_nyc_windows_use_targets_and_only_one_window_per_trip_km(self) -> None:
        stop_times = pd.DataFrame(
            {
                "trip_uid": ["trip-a", "trip-a", "trip-a"],
                "stop_id": ["1N", "2N", "3N"],
                "arrival_time": [0.0, 110.0, 220.0],
                "departure_time": [10.0, 120.0, 220.0],
            }
        )
        windows = _select_nyc_windows(
            stop_times,
            {("1", "2"): 1000.0, ("2", "1"): 1000.0, ("2", "3"): 1000.0, ("3", "2"): 1000.0},
        )

        self.assertEqual(len(windows), 2)
        self.assertFalse(windows.duplicated(["trip_uid", "km"]).any())
        self.assertEqual(windows.set_index("km").loc[1, "target_nyc_s"], 100.0)
        self.assertEqual(windows.set_index("km").loc[2, "target_nyc_s"], 200.0)

    def test_alignment_rejects_target_changes_between_phases(self) -> None:
        row = {
            "scenario_id": "Lima", "route_type": "in_line", "line": "L1",
            "start_stop_id": "a", "end_stop_id": "b", "hops": '["a", "b"]',
            "target": 100.0, "length_real_km": 1.0,
        }
        reference = pd.DataFrame([row])
        changed = reference.copy()
        changed.loc[0, "target"] = 101.0
        with self.assertRaises(ValueError):
            _validate_aligned_routes({("p0", "gat"): reference, ("p1", "gat"): changed})

    def test_phase_bin_report_keeps_all_phases_models_and_route_counts(self) -> None:
        source = pd.DataFrame(
            {
                "target": [100.0, 200.0],
                "pred": [110.0, 180.0],
                "tol_prox": [5.0, 5.0],
            }
        )
        routes = {
            (phase, model): source.assign(pred=source["pred"] + index)
            for index, (phase, model) in enumerate(
                (phase, model)
                for phase in ("p0", "p1", "p2", "p3")
                for model in ("gat", "gatv2")
            )
        }
        report = _phase_bin_performance(routes)
        self.assertEqual(len(report), 8)
        self.assertTrue(report["n_routes"].eq(2).all())
        self.assertEqual(set(report["phase"]), {"P0", "P1", "P2", "P3"})
        self.assertEqual(set(report["model"]), {"GAT", "GATv2"})


if __name__ == "__main__":
    unittest.main()
