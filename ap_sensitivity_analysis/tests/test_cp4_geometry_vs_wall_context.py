# ============================================================
# tests/test_cp4_geometry_vs_wall_context.py
# ------------------------------------------------------------
# Purpose:
# - Protect frozen CP3 references and verify CP4 link/top-AP comparisons.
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

from experiments.run_cp4_geometry_vs_wall_context import (  # noqa: E402
    build_representation_fidelity_comparison,
)
from positioning.cp4_data import (  # noqa: E402
    GEOMETRY_ONLY_PREDICTION_RELATIVE_PATH,
    prepare_cp4_geometry_only_twin,
)


PROTECTED_HASHES = {
    "config/cp3_single_ap_sensitivity.json": (
        "e9ec12b8df849d7c4706d80df3d07ea83a992ee4f4d85a701b4d6fd0c986d572"
    ),
    "positioning/ap_sensitivity.py": (
        "e898ebdb987d34acdbb7ff7a57c210189e788e397824621ec6ff0b334abf0264"
    ),
    "experiments/run_cp3_single_ap_sensitivity.py": (
        "1e8098322e5d31fd7b2b3c5bb13647328dec399dcae1ea7a5305beef8cfa45ee"
    ),
    "outputs/cp3/per_ap_sensitivity_measured.csv": (
        "a1b7e57267cbeea8575619de401cec336b56edde400cf294384f6f8a3d591973"
    ),
    "outputs/cp3/per_ap_sensitivity_twin.csv": (
        "e00f538aa5bc6d2f4f50c93702a21046df2939abcba6952e6c8dc3e689e2e263"
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sensitivity_frame(
    branch: str,
    deltas: list[float],
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "scenario": ["example"] * len(deltas),
            "branch": [branch] * len(deltas),
            "AP_id_raw": list(range(1, len(deltas) + 1)),
            "delta_RMSE_m": deltas,
            "n_paired_success": [5] * len(deltas),
            "n_newly_failed_rps": [0] * len(deltas),
        }
    )


class Checkpoint4RepresentationTests(unittest.TestCase):
    def test_frozen_cp3_inputs_are_unchanged(self):
        for relative_path, expected_hash in PROTECTED_HASHES.items():
            self.assertEqual(_sha256(WORKSPACE / relative_path), expected_hash)

    def test_geometry_and_wall_artifacts_have_the_same_official_link_domain(self):
        prepared = prepare_cp4_geometry_only_twin(REFERENCE_REPO)
        audit = prepared.link_domain_audit
        self.assertEqual(int(audit["geometry_only_links"].sum()), 1641)
        self.assertEqual(int(audit["wall_context_links"].sum()), 1641)
        self.assertEqual(int(audit["link_domain_differences"].sum()), 0)
        self.assertEqual(int(audit["measured_truth_differences"].sum()), 0)
        self.assertEqual(
            _sha256(REFERENCE_REPO / GEOMETRY_ONLY_PREDICTION_RELATIVE_PATH),
            "d67e282570923ca3bf525d206b9cad07a7f20a17d38324e2b84d79233573842c",
        )

    def test_highest_ap_ties_and_undefined_cases_are_preserved(self):
        measured = pd.concat(
            [
                _sensitivity_frame("RSS", [2.0, 2.0, 0.0]),
                _sensitivity_frame("RTT", [np.nan, np.nan, np.nan]),
            ],
            ignore_index=True,
        )
        geometry = pd.concat(
            [
                _sensitivity_frame("RSS", [3.0, 3.0, 0.0]),
                _sensitivity_frame("RTT", [np.nan, np.nan, np.nan]),
            ],
            ignore_index=True,
        )
        wall = pd.concat(
            [
                _sensitivity_frame("RSS", [3.0, 1.0, 0.0]),
                _sensitivity_frame("RTT", [np.nan, np.nan, np.nan]),
            ],
            ignore_index=True,
        )
        comparison, _ = build_representation_fidelity_comparison(
            measured,
            geometry,
            wall,
        )
        rss = comparison.loc[comparison["branch"] == "RSS"].iloc[0]
        rtt = comparison.loc[comparison["branch"] == "RTT"].iloc[0]
        self.assertEqual(rss.measured_highest_sensitivity_APs, "1;2")
        self.assertEqual(rss.geometry_only_highest_sensitivity_APs, "1;2")
        self.assertTrue(rss.geometry_only_highest_AP_agreement)
        self.assertFalse(rss.wall_context_highest_AP_agreement)
        self.assertEqual(rtt.geometry_only_highest_AP_status, "undefined_no_finite_sensitivity")
        self.assertEqual(rtt.wall_context_highest_AP_status, "undefined_no_finite_sensitivity")
        self.assertTrue(pd.isna(rtt.geometry_only_spearman_rho))
        self.assertTrue(pd.isna(rtt.wall_context_spearman_rho))


if __name__ == "__main__":
    unittest.main()
