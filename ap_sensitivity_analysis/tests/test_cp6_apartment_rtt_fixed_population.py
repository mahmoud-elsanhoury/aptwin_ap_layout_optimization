# ============================================================
# tests/test_cp6_apartment_rtt_fixed_population.py
# ------------------------------------------------------------
# Purpose:
# - Verify the CP6 Apartment RTT correction uses one RP population across APs.
#
# Scientific protocol:
# - Read only the saved CP6 validation positioning-estimate table.
# - Preserve failures and leave original CP6 results untouched.
# ============================================================

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from experiments.postprocess_cp6_apartment_rtt_fixed_population import (  # noqa: E402
    DEFAULT_INPUT,
    SEEDS,
    add_ranks_and_spearman,
    compute_correction,
    compute_seed_contributions,
    ensure_cp6_validation_input,
    fixed_population_membership,
)


class Checkpoint6FixedPopulationTests(unittest.TestCase):
    @staticmethod
    def synthetic_estimates() -> pd.DataFrame:
        errors = {
            2: {
                "A_removed": [5.0, 6.0, np.nan],
                "B_measured": [2.0, 2.0, 2.0],
                "C_twin": [3.0, 3.0, 3.0],
            },
            3: {
                "A_removed": [4.0, np.nan, 6.0],
                "B_measured": [2.0, 2.0, 2.0],
                "C_twin": [1.0, 1.0, 1.0],
            },
        }
        rows = []
        for ap_id, conditions in errors.items():
            for condition, values in conditions.items():
                for index, value in enumerate(values, start=1):
                    rows.append(
                        {
                            "scenario": "apartment",
                            "heldout_AP_id": ap_id,
                            "seed": 11,
                            "branch": "RTT",
                            "condition": condition,
                            "rp_key": f"rp{index}",
                            "success": np.isfinite(value),
                            "positioning_error_m": value,
                        }
                    )
        return pd.DataFrame(rows)

    def test_cross_ap_intersection_is_used_for_every_contribution(self):
        estimates = self.synthetic_estimates()
        membership = fixed_population_membership(estimates)
        included = membership.loc[
            membership["included_in_fixed_population"], "rp_key"
        ].tolist()
        self.assertEqual(included, ["rp1"])

        contributions = compute_seed_contributions(estimates, membership)
        self.assertTrue((contributions["n_fixed_population_rps"] == 1).all())
        ap2 = contributions.loc[contributions["heldout_AP_id"] == 2].iloc[0]
        ap3 = contributions.loc[contributions["heldout_AP_id"] == 3].iloc[0]
        self.assertAlmostEqual(float(ap2["S_measured_m"]), 3.0)
        self.assertAlmostEqual(float(ap2["S_twin_m"]), 2.0)
        self.assertAlmostEqual(float(ap3["S_measured_m"]), 2.0)
        self.assertAlmostEqual(float(ap3["S_twin_m"]), 3.0)
        self.assertEqual(int(ap2["n_failed_A_removed"]), 1)
        self.assertEqual(int(ap3["n_failed_A_removed"]), 1)

        ranked, summary = add_ranks_and_spearman(contributions)
        self.assertTrue(ranked["ranking_eligible"].all())
        self.assertAlmostEqual(float(summary["spearman_rho"]), -1.0)

    def test_constant_contribution_preserves_undefined_spearman(self):
        contributions = pd.DataFrame(
            {
                "seed": [11, 11],
                "n_fixed_population_rps": [3, 3],
                "S_measured_m": [1.0, 1.0],
                "S_twin_m": [2.0, 1.0],
                "status": ["defined", "defined"],
            }
        )
        _, summary = add_ranks_and_spearman(contributions)
        self.assertTrue(np.isnan(summary["spearman_rho"]))
        self.assertEqual(summary["status"], "undefined_constant_contribution")

    def test_saved_cp6_outputs_are_sufficient_and_validation_only(self):
        input_path = ensure_cp6_validation_input(DEFAULT_INPUT)
        self.assertNotIn("predictions", [part.lower() for part in input_path.parts])
        self.assertNotIn("test", input_path.name.lower())
        estimates = pd.read_csv(input_path, low_memory=False)
        memberships, contributions, per_seed, aggregate = compute_correction(estimates)
        self.assertEqual(sorted(per_seed["seed"].tolist()), SEEDS)
        self.assertEqual(len(contributions), 20)
        self.assertEqual(len(memberships), 80)
        self.assertTrue((per_seed["n_fixed_population_rps"] == 14).all())
        self.assertTrue((per_seed["n_APs_used"] == 4).all())
        self.assertEqual(len(aggregate), 1)


if __name__ == "__main__":
    unittest.main()
