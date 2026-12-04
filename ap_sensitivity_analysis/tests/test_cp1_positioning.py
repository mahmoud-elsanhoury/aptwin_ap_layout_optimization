# ============================================================
# tests/test_cp1_positioning.py
# ------------------------------------------------------------
# Purpose:
# - Verify four scientific properties of the positioning methods.
# ============================================================

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[1]
REFERENCE_REPO = WORKSPACE.parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from positioning.data_preparation import (  # noqa: E402
    SCENARIO_SCALES_M_PER_GRID_UNIT,
    grid_to_metres,
    prepare_measured_geometry,
    valid_rtt_sentinel_mask,
)
from positioning.rss_knn import common_ap_rmse  # noqa: E402
from positioning.rtt_multilateration import (  # noqa: E402
    physically_valid_rtt_mask,
    solve_multilateration,
)


class Checkpoint1PositioningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prepared = prepare_measured_geometry(REFERENCE_REPO)

    def test_grid_to_metre_conversion_for_every_scenario(self):
        coordinates = np.array([2.0, -1.0])
        for scenario, scale in SCENARIO_SCALES_M_PER_GRID_UNIT.items():
            with self.subTest(scenario=scenario):
                np.testing.assert_allclose(
                    grid_to_metres(coordinates, scenario), coordinates * scale
                )

    def test_measured_train_validation_rps_are_disjoint(self):
        train_keys = set(self.prepared.train_rps["rp_key"])
        validation_keys = set(self.prepared.val_rps["rp_key"])
        self.assertTrue(train_keys)
        self.assertTrue(validation_keys)
        self.assertFalse(train_keys.intersection(validation_keys))
        self.assertTrue(all("test" not in path.name.lower() for path in self.prepared.input_paths))
        self.assertTrue(all("predictions" not in path.parts for path in self.prepared.input_paths))

    def test_rss_distance_uses_only_common_aps_without_imputation(self):
        distance, common_count = common_ap_rmse(
            {1: -50.0, 2: -60.0},
            {2: -64.0, 3: -20.0},
        )
        self.assertEqual(common_count, 1)
        self.assertAlmostEqual(distance, 4.0)
        no_common_distance, no_common_count = common_ap_rmse({1: -50.0}, {2: -50.0})
        self.assertEqual(no_common_count, 0)
        self.assertTrue(np.isinf(no_common_distance))

    def test_rtt_validity_and_solver_feasibility(self):
        sentinel_mask = valid_rtt_sentinel_mask(
            [-1.0, 0.0, 99999.0, 100000.0, np.nan]
        )
        np.testing.assert_array_equal(sentinel_mask, [True, True, True, False, False])
        mask = physically_valid_rtt_mask([-1.0, 0.0, np.nan, 1.0, 5.0])
        np.testing.assert_array_equal(mask, [False, False, False, True, True])

        anchors = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
        truth = np.array([3.0, 4.0])
        ranges = np.linalg.norm(anchors - truth, axis=1)
        solved = solve_multilateration(anchors, ranges, loss="linear")
        self.assertTrue(solved.success, solved.failure_reason)
        np.testing.assert_allclose(solved.estimate_m, truth, atol=1e-6)

        robust = solve_multilateration(anchors, ranges, loss="huber", huber_scale=1.0)
        self.assertTrue(robust.success, robust.failure_reason)
        np.testing.assert_allclose(robust.estimate_m, truth, atol=1e-6)

        unidentifiable = solve_multilateration(
            np.array([[0.0, 0.0], [10.0, 0.0]]),
            np.array([5.0, 5.0]),
            loss="linear",
        )
        self.assertFalse(unidentifiable.success)
        self.assertEqual(unidentifiable.failure_reason, "nonidentifiable_ap_geometry")


if __name__ == "__main__":
    unittest.main()
