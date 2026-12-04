"""Focused tests for CP8A relocation-compatible held-out-AP validation."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import LineString

from experiments.run_cp8a_relocation_compatible_validation import verify_config
from positioning.relocation_compatible_validation import (
    FEATURES_RELOCATION_COMPATIBLE,
    FEATURE_INPUT_COLUMNS,
    MODEL_SOURCE,
    REMOVED_RAW_LOS_FEATURES,
    build_positioning_conditions,
    compute_relocation_compatible_features,
    load_wall_geometries,
    predict_observed_heldout_links,
    verify_saved_feature_reproduction,
)
from positioning.unseen_ap_validation import prepare_cp6_data, split_heldout_ap


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_REPO = PROJECT_ROOT.parent
CONFIG_PATH = (
    PROJECT_ROOT / "config" / "cp8a_relocation_compatible_model_validation.json"
)
FROZEN_PATH = PROJECT_ROOT / "outputs" / "cp1" / "frozen_positioning_config.json"
WALL_PATH = (
    REFERENCE_REPO
    / "floorplan_images"
    / "corrected"
    / "vector_floorplans_with_internal_walls.json"
)


class FakeBooster:
    """Minimal predictor used to verify target-free structural construction."""

    def __init__(self, predictions: list[float]) -> None:
        self.predictions = np.asarray(predictions, dtype=float)

    def predict(self, matrix) -> np.ndarray:
        if matrix.num_row() != len(self.predictions):
            raise AssertionError("Unexpected prediction matrix row count")
        return self.predictions.copy()


class TestCP8ARelocationCompatibleValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.prepared = prepare_cp6_data(REFERENCE_REPO)
        cls.config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        cls.frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))

    def test_feature_schema_removes_only_raw_los(self) -> None:
        original = self.config["training"]["features"] + REMOVED_RAW_LOS_FEATURES
        self.assertEqual(REMOVED_RAW_LOS_FEATURES, ["LOS_flag", "LOS_known"])
        self.assertEqual(len(FEATURES_RELOCATION_COMPATIBLE), 19)
        self.assertEqual(len(set(original)), 21)
        self.assertFalse(set(REMOVED_RAW_LOS_FEATURES) & set(
            FEATURES_RELOCATION_COMPATIBLE
        ))
        self.assertEqual(
            self.config["training"]["feature_inputs"],
            FEATURE_INPUT_COLUMNS + ["vector_floorplan_walls"],
        )

    def test_retained_features_reproduce_saved_train_and_validation(self) -> None:
        walls = load_wall_geometries(WALL_PATH)
        for saved in [
            self.prepared.xgb_train_joint_geometry,
            self.prepared.xgb_val_joint_geometry,
        ]:
            recomputed = compute_relocation_compatible_features(saved, walls)
            differences = verify_saved_feature_reproduction(saved, recomputed)
            self.assertLessEqual(max(differences.values()), 1e-12)

    def test_arbitrary_coordinate_features_need_no_identity_or_targets(self) -> None:
        geometries = pd.DataFrame(
            {
                "scenario": ["Synthetic"],
                "RX_x": [4.0],
                "RX_y": [3.0],
                "AP_x": [0.25],
                "AP_y": [1.5],
                "AP_id_raw": [999],
                "RSS_dBm": [-55.0],
                "RTT_m": [4.0],
                "LOS_flag": [1],
            }
        )
        walls = {
            "Synthetic": [
                {
                    "role": "internal",
                    "geometry": LineString([(2.0, 0.0), (2.0, 5.0)]),
                }
            ]
        }
        result = compute_relocation_compatible_features(geometries, walls)
        self.assertEqual(result.columns.tolist(), FEATURES_RELOCATION_COMPATIBLE)
        self.assertEqual(int(result.loc[0, "wall_cross_count_internal"]), 1)
        self.assertNotIn("AP_id_raw", result)
        self.assertNotIn("RSS_dBm", result)
        self.assertNotIn("RTT_m", result)
        self.assertNotIn("LOS_flag", result)

    def test_only_heldout_ap_removed_from_both_joint_valid_populations(self) -> None:
        scenario = "apartment"
        ap_id = int(
            self.prepared.xgb_val_joint_geometry.loc[
                self.prepared.xgb_val_joint_geometry["scenario"] == scenario,
                "AP_id_raw",
            ].iloc[0]
        )
        fitting, early, evaluation = split_heldout_ap(
            self.prepared.xgb_train_joint_geometry,
            self.prepared.xgb_val_joint_geometry,
            scenario,
            ap_id,
            self.prepared.rss_val,
        )
        for source, observed in [
            (self.prepared.xgb_train_joint_geometry, fitting),
            (self.prepared.xgb_val_joint_geometry, early),
        ]:
            expected = source.loc[
                ~(
                    (source["scenario"] == scenario)
                    & (source["AP_id_raw"].astype(int) == ap_id)
                )
            ].reset_index(drop=True)
            pd.testing.assert_frame_equal(observed, expected)
        self.assertTrue((evaluation["scenario"] == scenario).all())
        self.assertTrue((evaluation["AP_id_raw"].astype(int) == ap_id).all())

    def test_config_preserves_cp6_training_and_cp1_positioning(self) -> None:
        verify_config(self.config, self.frozen)
        self.assertFalse(self.config["scope"]["official_test_access_allowed"])
        self.assertFalse(self.config["scope"]["saved_prediction_access_allowed"])
        self.assertEqual(self.config["positioning"]["reported_branch"], "HYBRID")
        for path in self.prepared.input_paths:
            self.assertNotIn("predictions", [part.lower() for part in path.parts])
            self.assertNotIn("test", path.name.lower())

    def test_predictions_preserve_invalid_values_but_exclude_them_from_input(self) -> None:
        frame = self._heldout_frame("RTT_m")
        structural, usable = predict_observed_heldout_links(
            FakeBooster([-1.0, 101.0]),
            frame,
            FEATURES_RELOCATION_COMPATIBLE,
            modality="RTT",
            split="validation_query",
            seed=11,
        )
        self.assertEqual(structural["predicted_value"].tolist(), [-1.0, 101.0])
        self.assertEqual(structural["positioning_usable"].tolist(), [True, False])
        self.assertEqual(len(usable), 1)
        self.assertEqual(float(usable["RTT_m"].iloc[0]), -1.0)
        self.assertFalse(bool(usable["RTT_solver_valid"].iloc[0]))

    def test_condition_c_cannot_contain_measured_heldout_values(self) -> None:
        rss_reference = self._two_ap_frame("RSS_dBm", [-50.0, -60.0])
        rss_query = self._two_ap_frame("RSS_dBm", [-51.0, -61.0])
        rtt_query = self._two_ap_frame("RTT_m", [2.0, 3.0])
        heldout_rss_reference = rss_reference.loc[
            rss_reference["AP_id_raw"] == 1
        ].reset_index(drop=True)
        heldout_rss_query = rss_query.loc[
            rss_query["AP_id_raw"] == 1
        ].reset_index(drop=True)
        heldout_rtt_query = rtt_query.loc[
            rtt_query["AP_id_raw"] == 1
        ].reset_index(drop=True)
        _, twin_reference = predict_observed_heldout_links(
            FakeBooster([-80.0]),
            heldout_rss_reference,
            FEATURES_RELOCATION_COMPATIBLE,
            modality="RSS",
            split="train_reference",
            seed=11,
        )
        _, twin_rss = predict_observed_heldout_links(
            FakeBooster([-81.0]),
            heldout_rss_query,
            FEATURES_RELOCATION_COMPATIBLE,
            modality="RSS",
            split="validation_query",
            seed=11,
        )
        _, twin_rtt = predict_observed_heldout_links(
            FakeBooster([4.0]),
            heldout_rtt_query,
            FEATURES_RELOCATION_COMPATIBLE,
            modality="RTT",
            split="validation_query",
            seed=11,
        )
        conditions, audit = build_positioning_conditions(
            rss_reference,
            rss_query,
            rtt_query,
            twin_reference,
            twin_rss,
            twin_rtt,
            ap_id=1,
        )
        reference_c, rss_c, rtt_c = conditions["C_twin"]
        self.assertEqual(audit["n_C_measured_heldout_values"], 0)
        self.assertEqual(
            reference_c.loc[reference_c["AP_id_raw"] == 1, "RSS_dBm"].tolist(),
            [-80.0],
        )
        self.assertEqual(
            rss_c.loc[rss_c["AP_id_raw"] == 1, "RSS_dBm"].tolist(),
            [-81.0],
        )
        self.assertEqual(
            rtt_c.loc[rtt_c["AP_id_raw"] == 1, "RTT_m"].tolist(),
            [4.0],
        )
        for frame, source in [
            (reference_c, "RSS_source"),
            (rss_c, "RSS_source"),
            (rtt_c, "RTT_source"),
        ]:
            self.assertTrue(
                (frame.loc[frame["AP_id_raw"] == 1, source] == MODEL_SOURCE).all()
            )
            self.assertTrue(
                (
                    frame.loc[frame["AP_id_raw"] == 2, source]
                    == "measured_unchanged_AP"
                ).all()
            )

    def test_measured_condition_has_stable_order_across_heldout_aps(self) -> None:
        rss_reference = self._two_ap_frame("RSS_dBm", [-50.0, -60.0])
        rss_query = self._two_ap_frame("RSS_dBm", [-51.0, -61.0])
        rtt_query = self._two_ap_frame("RTT_m", [2.0, 3.0])
        measured_conditions = []
        for ap_id in [1, 2]:
            rss_ref_ap = rss_reference.loc[
                rss_reference["AP_id_raw"] == ap_id
            ].copy()
            rss_query_ap = rss_query.loc[rss_query["AP_id_raw"] == ap_id].copy()
            rtt_query_ap = rtt_query.loc[rtt_query["AP_id_raw"] == ap_id].copy()
            _, twin_ref = predict_observed_heldout_links(
                FakeBooster([-80.0]),
                rss_ref_ap,
                FEATURES_RELOCATION_COMPATIBLE,
                modality="RSS",
                split="train_reference",
                seed=11,
            )
            _, twin_rss = predict_observed_heldout_links(
                FakeBooster([-81.0]),
                rss_query_ap,
                FEATURES_RELOCATION_COMPATIBLE,
                modality="RSS",
                split="validation_query",
                seed=11,
            )
            _, twin_rtt = predict_observed_heldout_links(
                FakeBooster([4.0]),
                rtt_query_ap,
                FEATURES_RELOCATION_COMPATIBLE,
                modality="RTT",
                split="validation_query",
                seed=11,
            )
            conditions, _ = build_positioning_conditions(
                rss_reference,
                rss_query,
                rtt_query,
                twin_ref,
                twin_rss,
                twin_rtt,
                ap_id=ap_id,
            )
            measured_conditions.append(conditions["B_measured"])
        for first, second in zip(*measured_conditions):
            value_columns = [
                column
                for column in first.columns
                if not column.endswith("_source")
            ]
            pd.testing.assert_frame_equal(
                first[value_columns],
                second[value_columns],
            )

    @staticmethod
    def _heldout_frame(target: str) -> pd.DataFrame:
        rows = []
        for index in range(2):
            row = {
                "scenario": "Synthetic",
                "rp_key": f"rp{index}",
                "AP_id_raw": 1,
                "RX_x": float(index + 1),
                "RX_y": 2.0,
                "AP_x": 0.0,
                "AP_y": 0.0,
                "RP_x_m": float(index + 1),
                "RP_y_m": 2.0,
                "AP_x_m": 0.0,
                "AP_y_m": 0.0,
                target: 1.0,
            }
            row.update({feature: 0.0 for feature in FEATURES_RELOCATION_COMPATIBLE})
            row.update(
                {
                    "RX_x": float(index + 1),
                    "RX_y": 2.0,
                    "AP_x": 0.0,
                    "AP_y": 0.0,
                }
            )
            rows.append(row)
        return pd.DataFrame(rows)

    @classmethod
    def _two_ap_frame(
        cls,
        target: str,
        values: list[float],
    ) -> pd.DataFrame:
        frames = []
        for ap_id, value in zip([1, 2], values):
            frame = cls._heldout_frame(target).iloc[[0]].copy()
            frame["AP_id_raw"] = ap_id
            frame[target] = value
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    unittest.main()
