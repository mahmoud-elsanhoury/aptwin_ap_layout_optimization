# ============================================================
# tests/test_cp3_single_ap_sensitivity.py
# ------------------------------------------------------------
# Purpose:
# - Protect frozen CP1/CP2 inputs, scenario-scoped AP removal, paired metrics,
#   and within-scenario measured/twin rank agreement.
# ============================================================

from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from positioning.ap_sensitivity import (  # noqa: E402
    compare_sensitivity_rankings,
    compute_paired_sensitivity,
    remove_scenario_ap,
)


PROTECTED_HASHES = {
    "outputs/cp1/frozen_positioning_config.json": (
        "19b0fe2e9377cd822ae8c002becd0d8b9263e1a100c86090ed448d74327c21be"
    ),
    "config/cp2_positioning_fidelity.json": (
        "e66cb1a53d8276c29b0a4eea18101ec58fa020e85ef9d234a1ffb8f3ed032766"
    ),
    "positioning/cp2_data.py": (
        "f471ef2a9e03abd36614277d04f7734e65a032646f99d6612a9d92207976e250"
    ),
    "experiments/run_cp2_positioning_fidelity.py": (
        "892b245083086acf39edd1a6f8cd808afe65911d122107af6553a1013fb87e89"
    ),
    "outputs/cp2/positioning_estimates_all_sources.csv": (
        "053f2451473f2b299a3e63a406eb76b1f8ce694143b136834b25468c1de230f8"
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _estimate_frame(errors: list[float], success: list[bool]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "scenario": ["example"] * len(errors),
            "rp_key": [f"rp_{index}" for index in range(len(errors))],
            "true_x_m": np.zeros(len(errors)),
            "true_y_m": np.zeros(len(errors)),
            "estimate_x_m": [error if ok else np.nan for error, ok in zip(errors, success)],
            "estimate_y_m": np.zeros(len(errors)),
            "success": success,
        }
    )


class Checkpoint3SensitivityTests(unittest.TestCase):
    def test_frozen_cp1_and_cp2_artifacts_are_unchanged(self):
        for relative_path, expected_hash in PROTECTED_HASHES.items():
            self.assertEqual(_sha256(WORKSPACE / relative_path), expected_hash)

    def test_ap_removal_is_scenario_scoped_and_does_not_mutate_input(self):
        frame = pd.DataFrame(
            {
                "scenario": ["a", "a", "b"],
                "AP_id_raw": [1, 2, 1],
                "value": [10.0, 20.0, 30.0],
            }
        )
        original = frame.copy(deep=True)
        removed = remove_scenario_ap(frame, "a", 1)
        pd.testing.assert_frame_equal(frame, original)
        self.assertEqual(
            list(removed[["scenario", "AP_id_raw"]].itertuples(index=False, name=None)),
            [("a", 2), ("b", 1)],
        )

    def test_paired_sensitivity_excludes_new_failure_from_accuracy_delta(self):
        baseline = _estimate_frame([1.0, 2.0, 10.0], [True, True, True])
        removed = _estimate_frame([2.0, 4.0, 0.0], [True, True, False])
        result = compute_paired_sensitivity(baseline, removed)

        self.assertEqual(result["n_paired_success"], 2)
        self.assertEqual(result["n_newly_failed_rps"], 1)
        self.assertAlmostEqual(result["baseline_paired_RMSE_m"], np.sqrt(2.5))
        self.assertAlmostEqual(result["removed_paired_RMSE_m"], np.sqrt(10.0))
        self.assertAlmostEqual(
            result["delta_RMSE_m"], np.sqrt(10.0) - np.sqrt(2.5)
        )
        self.assertAlmostEqual(result["delta_median_error_m"], 1.5)
        self.assertAlmostEqual(result["delta_P95_error_m"], 1.95)

    def test_rank_agreement_is_computed_within_scenario_and_branch(self):
        base = {
            "scenario": ["example"] * 3,
            "branch": ["RSS"] * 3,
            "AP_id_raw": [1, 2, 3],
            "n_paired_success": [5, 5, 5],
            "n_newly_failed_rps": [0, 0, 0],
        }
        measured = pd.DataFrame({**base, "delta_RMSE_m": [3.0, 2.0, 1.0]})
        twin = pd.DataFrame({**base, "delta_RMSE_m": [30.0, 20.0, 10.0]})
        comparison, agreement = compare_sensitivity_rankings(measured, twin)

        np.testing.assert_allclose(comparison["measured_ap_rank"], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(comparison["twin_ap_rank"], [1.0, 2.0, 3.0])
        self.assertEqual(agreement.loc[0, "n_aps_used"], 3)
        self.assertAlmostEqual(agreement.loc[0, "spearman_rho"], 1.0)
        self.assertEqual(agreement.loc[0, "status"], "defined")


if __name__ == "__main__":
    unittest.main()
