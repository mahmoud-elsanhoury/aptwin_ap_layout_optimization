# ============================================================
# tests/test_cp5_pairwise_ap_removal.py
# ------------------------------------------------------------
# Purpose:
# - Protect frozen inputs and verify pair enumeration/removal/ranking populations.
# ============================================================

from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[1]
REFERENCE_REPO = WORKSPACE.parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from positioning.pairwise_sensitivity import (  # noqa: E402
    compare_pairwise_sensitivity,
    enumerate_unordered_ap_pairs,
    remove_scenario_ap_pair,
)


PROTECTED_HASHES = {
    "outputs/cp1/frozen_positioning_config.json": (
        "19b0fe2e9377cd822ae8c002becd0d8b9263e1a100c86090ed448d74327c21be"
    ),
    "positioning/cp2_data.py": (
        "f471ef2a9e03abd36614277d04f7734e65a032646f99d6612a9d92207976e250"
    ),
    "experiments/run_cp2_positioning_fidelity.py": (
        "892b245083086acf39edd1a6f8cd808afe65911d122107af6553a1013fb87e89"
    ),
    "config/cp3_single_ap_sensitivity.json": (
        "e9ec12b8df849d7c4706d80df3d07ea83a992ee4f4d85a701b4d6fd0c986d572"
    ),
    "positioning/ap_sensitivity.py": (
        "e898ebdb987d34acdbb7ff7a57c210189e788e397824621ec6ff0b334abf0264"
    ),
    "experiments/run_cp3_single_ap_sensitivity.py": (
        "1e8098322e5d31fd7b2b3c5bb13647328dec399dcae1ea7a5305beef8cfa45ee"
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pair_frame(
    branch: str,
    pairs: list[tuple[int, int]],
    deltas: list[float],
    failures: list[int],
) -> pd.DataFrame:
    n_total = 5
    return pd.DataFrame(
        {
            "scenario": ["example"] * len(pairs),
            "branch": [branch] * len(pairs),
            "AP_id_1": [pair[0] for pair in pairs],
            "AP_id_2": [pair[1] for pair in pairs],
            "delta_RMSE_m": deltas,
            "n_total_rps": [n_total] * len(pairs),
            "n_baseline_success": [n_total] * len(pairs),
            "n_removed_success": [n_total - value for value in failures],
            "n_paired_success": [n_total - value for value in failures],
            "n_newly_failed_rps": failures,
        }
    )


class Checkpoint5PairwiseTests(unittest.TestCase):
    def test_frozen_cp1_cp2_cp3_inputs_are_unchanged(self):
        for relative_path, expected_hash in PROTECTED_HASHES.items():
            self.assertEqual(_sha256(WORKSPACE / relative_path), expected_hash)
        prediction = (
            REFERENCE_REPO
            / "output_csvs"
            / "predictions"
            / "xgb_wall_context_seed22_geometry_test_predictions.csv"
        )
        self.assertEqual(
            _sha256(prediction),
            "b892fe522bf5d94ca3f1cc4c86fde15dd56cada4c13f3a99eee666487f25b4f8",
        )

    def test_pair_enumeration_and_removal_are_unordered_and_scenario_scoped(self):
        inventory = pd.DataFrame(
            {
                "scenario": ["a", "a", "a", "b"],
                "AP_id_raw": [3, 1, 2, 1],
            }
        )
        self.assertEqual(
            enumerate_unordered_ap_pairs(inventory, "a"),
            [(1, 2), (1, 3), (2, 3)],
        )
        frame = inventory.assign(value=[30.0, 10.0, 20.0, 40.0])
        original = frame.copy(deep=True)
        removed = remove_scenario_ap_pair(frame, "a", 3, 1)
        pd.testing.assert_frame_equal(frame, original)
        self.assertEqual(
            list(removed[["scenario", "AP_id_raw"]].itertuples(index=False, name=None)),
            [("a", 2), ("b", 1)],
        )

    def test_ranking_excludes_failures_and_preserves_ties_and_undefined_cases(self):
        rss_pairs = [(1, 2), (1, 3), (1, 4), (2, 3)]
        tied_pairs = [(1, 2), (1, 3), (2, 3)]
        measured = pd.concat(
            [
                _pair_frame("RSS", rss_pairs, [4.0, 3.0, 2.0, 1.0], [0, 0, 1, 0]),
                _pair_frame("HYBRID", tied_pairs, [2.0, 2.0, 1.0], [0, 0, 0]),
                _pair_frame("RTT", tied_pairs, [np.nan, np.nan, np.nan], [5, 5, 5]),
            ],
            ignore_index=True,
        )
        twin = pd.concat(
            [
                _pair_frame("RSS", rss_pairs, [40.0, 30.0, 20.0, 10.0], [0, 0, 0, 1]),
                _pair_frame("HYBRID", tied_pairs, [4.0, 4.0, 0.0], [0, 0, 0]),
                _pair_frame("RTT", tied_pairs, [np.nan, np.nan, np.nan], [5, 5, 5]),
            ],
            ignore_index=True,
        )
        comparison, summary = compare_pairwise_sensitivity(measured, twin)

        rss = summary.loc[summary["branch"] == "RSS"].iloc[0]
        hybrid = summary.loc[summary["branch"] == "HYBRID"].iloc[0]
        rtt = summary.loc[summary["branch"] == "RTT"].iloc[0]
        self.assertEqual(rss.n_pairs_ranked_full_population, 2)
        self.assertAlmostEqual(rss.spearman_rho, 1.0)
        self.assertEqual(rss.measured_highest_impact_AP_pairs, "1+2")
        self.assertEqual(rss.twin_highest_impact_AP_pairs, "1+2")
        self.assertTrue(rss.highest_impact_pair_agreement)
        self.assertEqual(rss.n_failure_causing_pairs_measured, 1)
        self.assertEqual(rss.n_failure_causing_pairs_twin, 1)
        self.assertEqual(
            int(comparison["ranking_eligible_full_population"].sum()),
            5,
        )

        self.assertEqual(hybrid.measured_highest_impact_AP_pairs, "1+2;1+3")
        self.assertEqual(hybrid.twin_highest_impact_AP_pairs, "1+2;1+3")
        self.assertTrue(hybrid.highest_impact_pair_agreement)
        self.assertAlmostEqual(hybrid.spearman_rho, 1.0)

        self.assertEqual(rtt.n_pairs_ranked_full_population, 0)
        self.assertEqual(
            rtt.spearman_status,
            "undefined_insufficient_fewer_than_two_eligible_pairs",
        )
        self.assertEqual(
            rtt.highest_impact_pair_status,
            "undefined_insufficient_fewer_than_two_eligible_pairs",
        )
        self.assertTrue(pd.isna(rtt.spearman_rho))
        self.assertTrue(pd.isna(rtt.highest_impact_pair_agreement))


if __name__ == "__main__":
    unittest.main()
