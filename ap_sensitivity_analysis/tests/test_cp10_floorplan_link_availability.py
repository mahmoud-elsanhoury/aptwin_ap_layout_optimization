"""Focused scientific-correctness tests for CP10 availability modelling."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from availability.link_availability import (
    FEATURES_FULL_WALL_CONTEXT,
    FEATURES_GEOMETRY,
    FEATURES_PATH_OBSTRUCTION,
    add_identity_probability_scores,
    attach_lams_ids,
    build_lams_bank,
    classify_measurements,
    ensure_cp10_input_path,
    identity_probability_metrics,
    reconstruct_availability,
    split_heldout_ap,
    training_prevalence,
    verify_feature_reproduction,
)
from experiments.run_cp10_floorplan_link_availability import verify_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_REPO = PROJECT_ROOT.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "cp10_floorplan_link_availability.json"
VECTOR_PATH = (
    REFERENCE_REPO
    / "floorplan_images"
    / "corrected"
    / "vector_floorplans_with_internal_walls.json"
)


class TestCP10FloorplanLinkAvailability(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        cls.data = reconstruct_availability(REFERENCE_REPO, cls.config)

    def test_config_and_feature_ladder_are_frozen_and_nested(self) -> None:
        verify_config(self.config)
        self.assertEqual(FEATURES_GEOMETRY, FEATURES_PATH_OBSTRUCTION[:7])
        self.assertEqual(FEATURES_PATH_OBSTRUCTION, FEATURES_FULL_WALL_CONTEXT[:11])
        forbidden = {
            "AP_id_raw",
            "RSS_dBm",
            "RTT_m",
            "LOS_flag",
            "LOS_known",
            "empirical_availability",
        }
        self.assertFalse(forbidden.intersection(FEATURES_FULL_WALL_CONTEXT))

    def test_official_test_and_prediction_paths_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(RuntimeError):
                ensure_cp10_input_path(root / "scenario_test.csv")
            with self.assertRaises(RuntimeError):
                ensure_cp10_input_path(root / "predictions" / "values.csv")
        for path in self.data.input_paths:
            self.assertNotIn("predictions", [part.lower() for part in path.parts])
            self.assertNotIn("test", path.name.lower())

    def test_validity_categories_preserve_rtt_failure_modes(self) -> None:
        rss = classify_measurements(pd.Series([-200.0, -201.0, -50.0, np.nan]), "RSS")
        self.assertEqual(rss["usable"].tolist(), [False, False, True, False])
        self.assertEqual(rss["raw_no_measurement_sentinel"].tolist(), [True, True, False, False])
        rtt = classify_measurements(
            pd.Series([100000.0, 100001.0, -1.0, 0.0, 1.0, np.nan]),
            "RTT",
        )
        self.assertEqual(rtt["usable"].tolist(), [False, False, False, False, True, False])
        self.assertEqual(rtt["raw_no_measurement_sentinel"].tolist(), [True, True, False, False, False, False])
        self.assertEqual(rtt["finite_nonpositive"].tolist(), [False, False, True, True, False, False])
        self.assertEqual(rtt.astype(int).sum(axis=1).tolist(), [1, 1, 1, 1, 1, 1])

    def test_raw_denominators_and_frozen_partitions_are_complete(self) -> None:
        identities = self.data.identities
        expected_repetitions = {
            "building": 120,
            "office": 120,
            "apartment": 120,
            "lecture_theatre": 60,
            "corridor": 60,
            "office2": 60,
        }
        for scenario, expected in expected_repetitions.items():
            observed = set(
                identities.loc[identities["scenario"].eq(scenario), "n_total"].astype(int)
            )
            self.assertEqual(observed, {expected})
        component_sum = (
            identities["n_success"]
            + identities["n_raw_no_measurement_sentinel"]
            + identities["n_finite_nonpositive"]
            + identities["n_nonfinite"]
        )
        pd.testing.assert_series_equal(component_sum, identities["n_total"], check_names=False)
        per_rp_partitions = identities.groupby("rp_key")["partition"].nunique()
        self.assertTrue((per_rp_partitions == 1).all())
        self.assertEqual(set(identities["partition"]), {"train", "validation"})

    def test_dead_corridor_ap_is_audited_but_not_given_a_coordinate(self) -> None:
        dead = self.data.identities.loc[
            self.data.identities["scenario"].eq("corridor")
            & self.data.identities["AP_id_raw"].astype(int).eq(1)
        ]
        self.assertFalse(dead.empty)
        self.assertTrue((dead["n_success"] == 0).all())
        self.assertFalse(dead["coordinate_available"].astype(bool).any())
        self.assertEqual(
            self.data.unavailable_aps[["scenario", "AP_id_raw"]].to_records(index=False).tolist(),
            [("corridor", 1)],
        )

    def test_heldout_ap_is_absent_from_fit_and_early_stopping(self) -> None:
        fitting, early, evaluation = split_heldout_ap(
            self.data.identities,
            "apartment",
            2,
            "RSS",
        )
        for frame in [fitting, early]:
            leaked = frame["scenario"].eq("apartment") & frame["AP_id_raw"].astype(int).eq(2)
            self.assertFalse(leaked.any())
        self.assertTrue(evaluation["scenario"].eq("apartment").all())
        self.assertTrue(evaluation["AP_id_raw"].astype(int).eq(2).all())
        self.assertTrue(fitting["partition"].eq("train").all())
        self.assertTrue(early["partition"].eq("validation").all())
        expected_prevalence = fitting["n_success"].sum() / fitting["n_total"].sum()
        self.assertAlmostEqual(training_prevalence(fitting), expected_prevalence)

    def test_identity_normalized_scores_do_not_weight_by_scan_count(self) -> None:
        evaluation = pd.DataFrame(
            {
                "scenario": ["s", "s"],
                "AP_id_raw": [1, 1],
                "rp_key": ["rp1", "rp2"],
                "modality": ["RSS", "RSS"],
                "partition": ["validation", "validation"],
                "RX_x": [0.0, 1.0],
                "RX_y": [0.0, 1.0],
                "AP_x": [2.0, 2.0],
                "AP_y": [2.0, 2.0],
                "n_total": [2, 100],
                "n_success": [2, 0],
                "n_unusable": [0, 100],
                "n_raw_no_measurement_sentinel": [0, 100],
                "n_finite_nonpositive": [0, 0],
                "n_nonfinite": [0, 0],
                "empirical_availability": [1.0, 0.0],
            }
        )
        scored = add_identity_probability_scores(evaluation, np.asarray([0.8, 0.2]))
        metrics = identity_probability_metrics(scored)
        self.assertAlmostEqual(metrics["log_loss"], -np.log(0.8))
        self.assertAlmostEqual(metrics["brier_score"], 0.04)

    def test_features_reproduce_trusted_artifacts(self) -> None:
        differences = verify_feature_reproduction(self.data.identities, REFERENCE_REPO)
        self.assertLessEqual(max(differences.values()), 1e-12)

    def test_existing_lams_is_generatable_without_radio_or_ap_identity_input(self) -> None:
        sample = self.data.identities.loc[
            self.data.identities["coordinate_available"].astype(bool)
        ].iloc[[0]].copy()
        sample["AP_id_raw"] = 999
        sample["n_success"] = 0
        sample["empirical_availability"] = 0.0
        bank, metadata = build_lams_bank(sample, VECTOR_PATH)
        self.assertEqual(bank.shape, (1, 3, 40, 40))
        self.assertTrue(np.isfinite(bank).all())
        self.assertEqual(len(metadata), 1)

    def test_coordinate_less_dead_ap_remains_explicitly_unavailable_for_lams(self) -> None:
        bank, metadata = build_lams_bank(self.data.identities, VECTOR_PATH)
        attached = attach_lams_ids(self.data.identities, metadata)
        active = attached["coordinate_available"].astype(bool)
        self.assertFalse(attached.loc[active, "image_id"].isna().any())
        self.assertTrue(attached.loc[~active, "image_id"].isna().all())
        self.assertEqual(bank.shape[0], int(attached.loc[active, ["scenario", "AP_id_raw", "rp_key"]].drop_duplicates().shape[0]))


if __name__ == "__main__":
    unittest.main()
