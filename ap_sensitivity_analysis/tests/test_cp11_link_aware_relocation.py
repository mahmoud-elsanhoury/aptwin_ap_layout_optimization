# ============================================================
# tests/test_cp11_link_aware_relocation.py
# ------------------------------------------------------------
# Purpose:
# - Protect the CP11 paired-state likelihood, held-out isolation, deterministic
#   sampling, and frozen RSS positioning integration.
# ============================================================

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from availability.link_availability import FEATURES_FULL_WALL_CONTEXT
from availability.link_aware_relocation import (
    _aggregate_paired_ap,
    cell_rngs,
    estimate_rss_batch_stable_topk,
    ensure_cp11_input_path,
    heldout_joint_split,
    rss_estimates_from_states,
    sample_joint_states,
    supported_state_codes,
)
from planning.relocation_robustness import (
    FastRSSState,
    build_fast_rss_state,
    estimate_rss_batch,
    required_bernoulli_repetitions,
)
from positioning.unseen_ap_validation import estimate_rss_positions_for_population


class CP11LinkAwareRelocationTests(unittest.TestCase):
    def test_paired_state_reconstruction_keeps_four_states(self) -> None:
        base = pd.DataFrame(
            {
                "rp_key": ["s_0_0"] * 4,
                "RX_x": [0.0] * 4,
                "RX_y": [0.0] * 4,
            }
        )
        result = _aggregate_paired_ap(
            base,
            pd.Series([-50.0, -200.0, -50.0, -200.0]),
            pd.Series([1000.0, 2000.0, 100000.0, 100000.0]),
            scenario="s",
            ap_id=1,
        ).iloc[0]
        self.assertEqual(int(result.n_neither), 1)
        self.assertEqual(int(result.n_RSS_only), 1)
        self.assertEqual(int(result.n_RTT_only), 1)
        self.assertEqual(int(result.n_both), 1)
        self.assertEqual(int(result.n_total), 4)
        self.assertAlmostEqual(float(result.RSS_conditional_target), -50.0)
        self.assertAlmostEqual(float(result.RTT_conditional_target), 1.5)

    def test_data_proven_structural_zero_is_preserved(self) -> None:
        support = pd.DataFrame(
            {
                "state_code": [0, 1, 2, 3],
                "globally_supported": [True, True, False, True],
            }
        )
        self.assertEqual(supported_state_codes(support), (0, 1, 3))
        probabilities = np.asarray([[0.2, 0.3, 0.0, 0.5]], dtype=float)
        uniforms = np.linspace(0.0, 0.999, 1000, dtype=float)[:, None]
        states = sample_joint_states(probabilities, uniforms)
        self.assertFalse((states == 2).any())
        self.assertEqual(set(np.unique(states)), {0, 1, 3})

    def test_heldout_ap_is_absent_from_fit_and_early_stopping(self) -> None:
        rows = []
        for scenario in ["a", "b"]:
            for ap_id in [1, 2]:
                for partition in ["train", "validation"]:
                    row = {
                        "scenario": scenario,
                        "AP_id_raw": ap_id,
                        "partition": partition,
                        "coordinate_available": True,
                    }
                    rows.append(row)
        fitting, early, evaluation = heldout_joint_split(pd.DataFrame(rows), "a", 1)
        self.assertFalse(
            (fitting["scenario"].eq("a") & fitting["AP_id_raw"].eq(1)).any()
        )
        self.assertFalse(
            (early["scenario"].eq("a") & early["AP_id_raw"].eq(1)).any()
        )
        self.assertEqual(len(evaluation), 1)
        self.assertEqual(evaluation.iloc[0]["partition"], "validation")

    def test_rng_streams_are_deterministic_and_combination_specific(self) -> None:
        first = cell_rngs(
            1234,
            scenario_index=0,
            availability_seed_index=0,
            rss_seed_index=0,
            rtt_seed_index=0,
        )
        second = cell_rngs(
            1234,
            scenario_index=0,
            availability_seed_index=0,
            rss_seed_index=0,
            rtt_seed_index=0,
        )
        np.testing.assert_array_equal(first[0].random(10), second[0].random(10))
        np.testing.assert_array_equal(first[1].random(10), second[1].random(10))
        changed = cell_rngs(
            1234,
            scenario_index=0,
            availability_seed_index=0,
            rss_seed_index=1,
            rtt_seed_index=0,
        )
        self.assertFalse(np.array_equal(second[0].random(10), changed[0].random(10)))

    def test_precision_rule_is_exactly_the_approved_9604(self) -> None:
        self.assertEqual(
            required_bernoulli_repetitions(
                two_sided_normal_quantile=1.96,
                maximum_worst_case_half_width=0.01,
            ),
            9604,
        )

    def test_fast_RSS_link_states_match_frozen_exact_KNN(self) -> None:
        reference = pd.DataFrame(
            [
                ["s", "r1", 0.0, 0.0, 1, -50.0],
                ["s", "r2", 2.0, 0.0, 1, -70.0],
            ],
            columns=["scenario", "rp_key", "RP_x_m", "RP_y_m", "AP_id_raw", "RSS_dBm"],
        )
        query = pd.DataFrame(
            [["s", "q", 1.0, 0.0, 1, -60.0]],
            columns=["scenario", "rp_key", "RP_x_m", "RP_y_m", "AP_id_raw", "RSS_dBm"],
        )
        frozen_rps = pd.DataFrame(
            [["s", "q", 1.0, 0.0]],
            columns=["scenario", "rp_key", "RP_x_m", "RP_y_m"],
        )
        ref_prediction = pd.DataFrame(
            {
                "rp_key": ["r1", "r2"],
                "predicted_value": [-40.0, -80.0],
            }
        )
        query_prediction = pd.DataFrame(
            {"rp_key": ["q"], "predicted_value": [-60.0]}
        )
        state = build_fast_rss_state(
            reference,
            query,
            frozen_rps,
            ref_prediction,
            query_prediction,
            ap_id=2,
            k=1,
        )
        estimates, success, _, _ = rss_estimates_from_states(
            state,
            np.asarray([[3, 3]], dtype=np.int8),
            np.asarray([[3]], dtype=np.int8),
        )
        exact_reference = pd.concat(
            [
                reference,
                pd.DataFrame(
                    [
                        ["s", "r1", 0.0, 0.0, 2, -40.0],
                        ["s", "r2", 2.0, 0.0, 2, -80.0],
                    ],
                    columns=reference.columns,
                ),
            ],
            ignore_index=True,
        )
        exact_query = pd.concat(
            [
                query,
                pd.DataFrame(
                    [["s", "q", 1.0, 0.0, 2, -60.0]], columns=query.columns
                ),
            ],
            ignore_index=True,
        )
        exact = estimate_rss_positions_for_population(
            exact_reference, exact_query, frozen_rps, k=1
        )
        self.assertTrue(bool(success[0, 0]))
        np.testing.assert_allclose(
            estimates[0, 0],
            exact.loc[0, ["estimate_x_m", "estimate_y_m"]].to_numpy(dtype=float),
            rtol=0.0,
            atol=0.0,
        )

    def test_partition_topk_is_exactly_the_inherited_stable_batch_path(self) -> None:
        generator = np.random.default_rng(117)
        batch, n_query, n_reference = 9, 5, 31
        state = FastRSSState(
            query_rp_keys=tuple(f"q{index:02d}" for index in range(n_query)),
            truth_positions_m=np.zeros((n_query, 2), dtype=float),
            reference_rp_keys=tuple(f"r{index:02d}" for index in range(n_reference)),
            reference_positions_m=generator.normal(size=(n_reference, 2)),
            fixed_squared_difference=generator.integers(
                0, 7, size=(n_query, n_reference)
            ).astype(float),
            fixed_common_count=generator.integers(
                0, 4, size=(n_query, n_reference)
            ).astype(np.int16),
            reference_link_slot=np.arange(n_reference, dtype=int),
            query_link_slot=np.arange(n_query, dtype=int),
            reference_base_prediction=generator.normal(-65.0, 8.0, n_reference),
            query_base_prediction=generator.normal(-65.0, 8.0, n_query),
            k=21,
        )
        reference_draws = generator.normal(size=(batch, n_reference))
        query_draws = generator.normal(size=(batch, n_query))
        reference_draws[0, ::3] = np.nan
        query_draws[1, ::2] = np.nan
        inherited_position, inherited_success = estimate_rss_batch(
            state, reference_draws, query_draws
        )
        partition_position, partition_success = estimate_rss_batch_stable_topk(
            state, reference_draws, query_draws
        )
        np.testing.assert_array_equal(partition_success, inherited_success)
        np.testing.assert_allclose(
            partition_position,
            inherited_position,
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )

    def test_official_test_and_prediction_paths_are_rejected(self) -> None:
        with self.assertRaises(RuntimeError):
            ensure_cp11_input_path(Path("official_test.csv"))
        with self.assertRaises(RuntimeError):
            ensure_cp11_input_path(Path("predictions") / "anything.csv")

    def test_feature_schema_remains_exactly_19(self) -> None:
        self.assertEqual(len(FEATURES_FULL_WALL_CONTEXT), 19)


if __name__ == "__main__":
    unittest.main()
