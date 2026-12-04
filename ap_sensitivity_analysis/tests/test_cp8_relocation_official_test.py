# ============================================================
# tests/test_cp8_relocation_official_test.py
# ------------------------------------------------------------
# Purpose:
# - Verify common-population freezing and prespecified test comparisons.
#
# Scientific protocol:
# - Use synthetic frames only; do not open an official-test artifact.
# ============================================================

"""Focused pre-access checks for the final CP8 official-test evaluation."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from planning.relocation_official_test import (
    SEEDS,
    aggregate_fixed_model_seeds,
    comparison_changes,
    condition_metrics_on_frozen_population,
    freeze_common_test_population,
)


class CP8RelocationOfficialTestChecks(unittest.TestCase):
    def test_population_requires_success_for_all_eleven_frozen_cases(self) -> None:
        test_rps = self._test_rps()
        estimates = self._estimates()
        population = freeze_common_test_population(estimates, test_rps)
        included = population.set_index("rp_key")[
            "included_in_frozen_comparison_population"
        ].to_dict()
        self.assertEqual(included, {"rp1": True, "rp2": True, "rp3": False})
        self.assertEqual(
            int(population.set_index("rp_key").loc["rp3", "n_successful_positioning_cases"]),
            10,
        )

    def test_metrics_do_not_shrink_or_penalize_the_frozen_population(self) -> None:
        test_rps = self._test_rps()
        estimates = self._estimates()
        population = freeze_common_test_population(estimates, test_rps)
        metrics, failures = condition_metrics_on_frozen_population(
            estimates,
            population,
        )
        measured = metrics.loc[metrics["condition"] == "measured_original"].iloc[0]
        self.assertEqual(int(measured["n_frozen_common_RPs"]), 2)
        self.assertAlmostEqual(float(measured["RMSE_m"]), np.sqrt(0.5))
        failed = metrics.loc[
            (metrics["condition"] == "twin_origin") & (metrics["seed"] == 11)
        ].iloc[0]
        self.assertEqual(int(failed["n_failed_full_test_RPs"]), 1)
        self.assertAlmostEqual(float(failed["failure_rate_full_test"]), 1.0 / 3.0)
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures["rp_key"].iloc[0], "rp3")

    def test_comparisons_and_seed_aggregation_use_every_fixed_seed(self) -> None:
        rows = [self._metric("measured_original", -1, 2.0)]
        for seed in SEEDS:
            rows.append(self._metric("twin_origin", seed, 2.5))
            rows.append(self._metric("frozen_relocation", seed, 1.5))
        changes = comparison_changes(pd.DataFrame(rows))
        relocation_measured = changes.loc[
            changes["comparison"] == "frozen_relocation_minus_measured_original"
        ]
        self.assertEqual(sorted(relocation_measured["seed"].tolist()), SEEDS)
        np.testing.assert_allclose(relocation_measured["delta_RMSE_m"], -0.5)
        summary = aggregate_fixed_model_seeds(
            changes,
            group_columns=["scope", "scenario", "comparison"],
            value_columns=["delta_RMSE_m"],
        )
        selected = summary.loc[
            summary["comparison"] == "frozen_relocation_minus_twin_origin"
        ].iloc[0]
        self.assertAlmostEqual(float(selected["delta_RMSE_m_mean"]), -1.0)
        self.assertAlmostEqual(float(selected["delta_RMSE_m_sample_std"]), 0.0)

    @staticmethod
    def _test_rps() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "scenario": ["synthetic"] * 3,
                "rp_key": ["rp1", "rp2", "rp3"],
                "RP_x_m": [0.0, 1.0, 2.0],
                "RP_y_m": [0.0, 0.0, 0.0],
            }
        )

    @classmethod
    def _estimates(cls) -> pd.DataFrame:
        rows = []
        for condition, seeds in [
            ("measured_original", [-1]),
            ("twin_origin", SEEDS),
            ("frozen_relocation", SEEDS),
        ]:
            for seed in seeds:
                for index, rp_key in enumerate(["rp1", "rp2", "rp3"]):
                    success = not (
                        condition == "twin_origin" and seed == 11 and rp_key == "rp3"
                    )
                    rows.append(
                        {
                            "scenario": "synthetic",
                            "rp_key": rp_key,
                            "condition": condition,
                            "seed": seed,
                            "true_x_m": float(index),
                            "true_y_m": 0.0,
                            "estimate_x_m": float(index) + (0.0 if index == 0 else 1.0),
                            "estimate_y_m": 0.0,
                            "success": success,
                            "failure_reason": "" if success else "synthetic_failure",
                        }
                    )
        return pd.DataFrame(rows)

    @staticmethod
    def _metric(condition: str, seed: int, rmse: float) -> dict:
        return {
            "scope": "scenario",
            "scenario": "synthetic",
            "condition": condition,
            "seed": seed,
            "RMSE_m": rmse,
            "median_error_m": rmse + 0.1,
            "P95_error_m": rmse + 0.2,
        }


if __name__ == "__main__":
    unittest.main()
