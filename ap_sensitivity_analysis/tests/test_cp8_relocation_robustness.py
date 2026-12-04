# ============================================================
# tests/test_cp8_relocation_robustness.py
# ------------------------------------------------------------
# Purpose:
# - Protect the frozen CP8 precision, RNG, residual pairing, and fast RSS path.
#
# Scientific protocol:
# - Use synthetic data only; no official-test path or artifact is accessed.
# ============================================================

"""Focused scientific tests for CP8 relocation robustness."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from planning.relocation_robustness import (
    build_fast_rss_state,
    cell_rngs,
    estimate_rss_batch,
    paired_query_residual_pool,
    required_bernoulli_repetitions,
)
from positioning.rss_knn import build_neighbour_registry, estimate_from_registry


class CP8RelocationRobustnessTests(unittest.TestCase):
    def test_approved_worst_case_precision_requires_9604_repetitions(self) -> None:
        count = required_bernoulli_repetitions(
            two_sided_normal_quantile=1.96,
            maximum_worst_case_half_width=0.01,
        )
        self.assertEqual(count, 9604)
        self.assertLessEqual(1.96 * 0.5 / np.sqrt(count), 0.01)

    def test_rng_cells_and_substreams_are_deterministic_and_distinct(self) -> None:
        first_ref, first_query = cell_rngs(
            base_entropy=123456,
            scenario_index=2,
            model_seed_index=3,
        )
        second_ref, second_query = cell_rngs(
            base_entropy=123456,
            scenario_index=2,
            model_seed_index=3,
        )
        np.testing.assert_array_equal(
            first_ref.integers(0, 1000, size=20),
            second_ref.integers(0, 1000, size=20),
        )
        np.testing.assert_array_equal(
            first_query.integers(0, 1000, size=20),
            second_query.integers(0, 1000, size=20),
        )
        ref, query = cell_rngs(
            base_entropy=123456,
            scenario_index=2,
            model_seed_index=3,
        )
        self.assertFalse(
            np.array_equal(
                ref.integers(0, 2**31, size=20),
                query.integers(0, 2**31, size=20),
            )
        )

    def test_query_residuals_are_sign_correct_and_RSS_RTT_paired(self) -> None:
        archived = pd.DataFrame(
            [
                self._residual_row("rp2", "RTT", -1.5),
                self._residual_row("rp1", "RSS", 4.0),
                self._residual_row("rp1", "RTT", 1.0),
                self._residual_row("rp2", "RSS", -2.0),
            ]
        )
        paired = paired_query_residual_pool(
            archived,
            scenario="synthetic",
            ap_id=7,
            seed=11,
        )
        self.assertEqual(paired["rp_key"].tolist(), ["rp1", "rp2"])
        np.testing.assert_allclose(
            paired["RSS_residual_measured_minus_predicted_dB"],
            [-4.0, 2.0],
        )
        np.testing.assert_allclose(
            paired["RTT_residual_measured_minus_predicted_m"],
            [-1.0, 1.5],
        )

    def test_fast_RSS_batch_matches_frozen_common_AP_KNN(self) -> None:
        reference = pd.DataFrame(
            [
                self._rss_row("r1", 0.0, 0.0, 1, -50.0),
                self._rss_row("r1", 0.0, 0.0, 2, -65.0),
                self._rss_row("r2", 2.0, 0.0, 1, -60.0),
                self._rss_row("r2", 2.0, 0.0, 2, -75.0),
            ]
        )
        query = pd.DataFrame(
            [
                self._rss_row("q1", 1.0, 0.0, 1, -54.0),
                self._rss_row("q1", 1.0, 0.0, 2, -70.0),
            ]
        )
        frozen_rps = pd.DataFrame(
            {
                "scenario": ["synthetic"],
                "rp_key": ["q1"],
                "RP_x_m": [1.0],
                "RP_y_m": [0.0],
            }
        )
        ref_predictions = pd.DataFrame(
            {
                "rp_key": ["r1", "r2"],
                "predicted_value": [-66.0, -76.0],
            }
        )
        query_predictions = pd.DataFrame(
            {"rp_key": ["q1"], "predicted_value": [-71.0]}
        )
        state = build_fast_rss_state(
            reference,
            query,
            frozen_rps,
            ref_predictions,
            query_predictions,
            ap_id=2,
            k=1,
        )
        ref_draws = np.asarray([[1.0, -3.0], [-150.0, -150.0]])
        query_draws = np.asarray([[2.0], [-150.0]])
        fast, fast_success = estimate_rss_batch(state, ref_draws, query_draws)

        for repetition in range(2):
            ref_selected = ref_predictions.copy()
            ref_selected["RSS_dBm"] = (
                ref_selected["predicted_value"] + ref_draws[repetition]
            )
            ref_selected["scenario"] = "synthetic"
            ref_selected["AP_id_raw"] = 2
            ref_selected = ref_selected.merge(
                reference[["rp_key", "RP_x_m", "RP_y_m"]].drop_duplicates(),
                on="rp_key",
                validate="one_to_one",
            )
            query_selected = query_predictions.copy()
            query_selected["RSS_dBm"] = (
                query_selected["predicted_value"] + query_draws[repetition]
            )
            query_selected["scenario"] = "synthetic"
            query_selected["AP_id_raw"] = 2
            query_selected["RP_x_m"] = 1.0
            query_selected["RP_y_m"] = 0.0
            exact_reference = pd.concat(
                [
                    reference.loc[reference["AP_id_raw"] == 1],
                    ref_selected.loc[ref_selected["RSS_dBm"] > -200.0],
                ],
                ignore_index=True,
            )
            exact_query = pd.concat(
                [
                    query.loc[query["AP_id_raw"] == 1],
                    query_selected.loc[query_selected["RSS_dBm"] > -200.0],
                ],
                ignore_index=True,
            )
            exact = estimate_from_registry(
                build_neighbour_registry(exact_reference, exact_query),
                k=1,
                weighted=False,
            )
            self.assertEqual(bool(fast_success[repetition, 0]), bool(exact.success.iloc[0]))
            np.testing.assert_allclose(
                fast[repetition, 0],
                exact.loc[0, ["estimate_x_m", "estimate_y_m"]].to_numpy(dtype=float),
                rtol=0.0,
                atol=1e-12,
            )

    @staticmethod
    def _residual_row(rp_key: str, modality: str, residual: float) -> dict:
        return {
            "heldout_scenario": "synthetic",
            "heldout_AP_id": 7,
            "seed": 11,
            "modality": modality,
            "rp_key": rp_key,
            "prediction_finite": True,
            "residual_pred_minus_measured": residual,
        }

    @staticmethod
    def _rss_row(
        rp_key: str,
        x_m: float,
        y_m: float,
        ap_id: int,
        rss: float,
    ) -> dict:
        return {
            "scenario": "synthetic",
            "rp_key": rp_key,
            "RP_x_m": x_m,
            "RP_y_m": y_m,
            "AP_id_raw": ap_id,
            "RSS_dBm": rss,
        }


if __name__ == "__main__":
    unittest.main()
