# ============================================================
# tests/test_cp6_unseen_ap_validation.py
# ------------------------------------------------------------
# Purpose:
# - Protect the specified unseen-AP fitting population, AP holdout, frozen model
#   specification, measurement validity, and positioning contribution logic.
#
# Scientific protocol:
# - Read only training/validation inputs used by CP6.
# - Keep this validation test independent of official-test result files.
# ============================================================

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[1]
REFERENCE_REPO = WORKSPACE.parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from experiments.run_cp6_unseen_ap_validation import (  # noqa: E402
    PROTECTED_PATHS,
    verify_config_semantics,
    verify_protected_configuration,
)
from positioning.unseen_ap_validation import (  # noqa: E402
    FEATURES_WALL_CONTEXT,
    compare_positioning_conditions,
    compute_contribution_rankings,
    fit_frozen_xgb,
    measurement_prediction_finite_mask,
    positioning_prediction_validity_mask,
    predicted_measurement_frame,
    prepare_cp6_data,
    split_heldout_ap,
)


CONFIG_PATH = WORKSPACE / "config" / "cp6_unseen_ap_validation.json"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FakeXGBRegressor:
    """Minimal capture double proving the arrays passed to XGBoost."""

    fit_shape: tuple[int, int] | None = None
    early_shape: tuple[int, int] | None = None

    def __init__(self, **parameters):
        self.parameters = parameters
        self.best_iteration = 0

    def fit(self, x_fit, y_fit, eval_set, verbose=False):
        del y_fit, verbose
        self.__class__.fit_shape = tuple(x_fit.shape)
        self.__class__.early_shape = tuple(eval_set[0][0].shape)
        return self

    def evals_result(self):
        return {"validation_0": {"rmse": [1.0]}}

    def predict(self, x_eval, iteration_range):
        if iteration_range != (0, 1):
            raise AssertionError("Prediction did not use the best iteration")
        return np.zeros(len(x_eval), dtype=float)


class Checkpoint6PreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with CONFIG_PATH.open("r", encoding="utf-8") as handle:
            cls.config = json.load(handle)
        cls.read_paths: list[Path] = []
        real_read_csv = pd.read_csv

        def recorded_read_csv(path, *args, **kwargs):
            if isinstance(path, (str, Path)):
                cls.read_paths.append(Path(path).resolve())
            return real_read_csv(path, *args, **kwargs)

        with patch("pandas.read_csv", side_effect=recorded_read_csv):
            cls.prepared = prepare_cp6_data(REFERENCE_REPO)

    def test_only_training_validation_paths_are_read(self):
        self.assertTrue(self.read_paths)
        for path in self.read_paths:
            with self.subTest(path=path):
                self.assertNotIn("predictions", [part.lower() for part in path.parts])
                self.assertNotIn("test", path.name.lower())
        for path in self.prepared.input_paths:
            self.assertNotIn("predictions", [part.lower() for part in path.parts])
            self.assertNotIn("test", path.name.lower())

    def test_joint_valid_rows_are_aggregated_to_verified_geometry(self):
        train = self.prepared.xgb_train_joint_geometry
        validation = self.prepared.xgb_val_joint_geometry
        self.assertEqual(len(train), 4148)
        self.assertEqual(len(validation), 737)
        self.assertEqual(int(train["n_repeat_joint_valid"].sum()), 417378)
        self.assertEqual(int(validation["n_repeat_joint_valid"].sum()), 76215)
        self.assertFalse(train.duplicated(["scenario", "rp_key", "AP_id_raw"]).any())
        self.assertFalse(
            validation.duplicated(["scenario", "rp_key", "AP_id_raw"]).any()
        )

    def test_only_heldout_ap_is_removed_from_fit_and_early_stopping(self):
        train = self.prepared.xgb_train_joint_geometry
        validation = self.prepared.xgb_val_joint_geometry
        fitting, early, evaluation = split_heldout_ap(
            train,
            validation,
            "apartment",
            2,
            self.prepared.rss_val,
        )
        train_mask = (train["scenario"] == "apartment") & (
            train["AP_id_raw"].astype(int) == 2
        )
        validation_mask = (validation["scenario"] == "apartment") & (
            validation["AP_id_raw"].astype(int) == 2
        )
        pd.testing.assert_frame_equal(
            fitting,
            train.loc[~train_mask].reset_index(drop=True),
        )
        pd.testing.assert_frame_equal(
            early,
            validation.loc[~validation_mask].reset_index(drop=True),
        )
        self.assertFalse(
            ((fitting["scenario"] == "apartment") & (fitting["AP_id_raw"] == 2)).any()
        )
        self.assertFalse(
            ((early["scenario"] == "apartment") & (early["AP_id_raw"] == 2)).any()
        )
        self.assertEqual(len(evaluation), 16)

    def test_xgboost_receives_geometry_arrays_in_frozen_feature_order(self):
        fitting, early, evaluation = split_heldout_ap(
            self.prepared.xgb_train_joint_geometry,
            self.prepared.xgb_val_joint_geometry,
            "apartment",
            2,
            self.prepared.rss_val,
        )
        with patch(
            "positioning.unseen_ap_validation.XGBRegressor",
            FakeXGBRegressor,
        ):
            fitted = fit_frozen_xgb(
                fitting,
                early,
                evaluation,
                target="RSS_dBm",
                features=self.config["training"]["features"],
                base_parameters=self.config["training"]["xgb_parameters"],
                seed=11,
            )
        self.assertEqual(FakeXGBRegressor.fit_shape, (len(fitting), 21))
        self.assertEqual(FakeXGBRegressor.early_shape, (len(early), 21))
        self.assertEqual(self.config["training"]["features"], FEATURES_WALL_CONTEXT)
        self.assertEqual(fitted.best_iteration, 0)

    def test_frozen_model_and_positioning_provenance_is_unchanged(self):
        verify_config_semantics(self.config)
        observed = verify_protected_configuration(self.config)
        self.assertEqual(observed, self.config["protected_sha256"])
        for label, path in PROTECTED_PATHS.items():
            with self.subTest(label=label):
                self.assertEqual(file_sha256(path), self.config["protected_sha256"][label])

    def test_measurement_and_positioning_validity_are_separate(self):
        np.testing.assert_array_equal(
            measurement_prediction_finite_mask([-250.0, -200.0, -199.0, np.nan]),
            [True, True, True, False],
        )
        np.testing.assert_array_equal(
            positioning_prediction_validity_mask(
                "RSS", [-250.0, -200.0, -199.0, np.nan]
            ),
            [False, False, True, False],
        )
        np.testing.assert_array_equal(
            positioning_prediction_validity_mask(
                "RTT", [-1.0, 0.0, 99.9, 100.0, np.inf]
            ),
            [True, True, True, False, False],
        )

        measured = pd.DataFrame(
            {
                "scenario": ["apartment"],
                "rp_key": ["apartment_0.0_1.0"],
                "AP_id_raw": [2],
                "RTT_m": [1.0],
            }
        )
        residual = pd.DataFrame(
            {
                "scenario": ["apartment"],
                "rp_key": ["apartment_0.0_1.0"],
                "AP_id_raw": [2],
                "predicted_value": [-1.0],
            }
        )
        twin = predicted_measurement_frame(measured, residual, modality="RTT")
        self.assertEqual(len(twin), 1)
        self.assertEqual(float(twin.loc[0, "RTT_m"]), -1.0)
        self.assertFalse(bool(twin.loc[0, "RTT_solver_valid"]))

    def test_common_population_contribution_and_rank_logic(self):
        def estimates(errors, successes):
            return pd.DataFrame(
                {
                    "scenario": ["apartment", "apartment"],
                    "rp_key": ["rp1", "rp2"],
                    "true_x_m": [0.0, 0.0],
                    "true_y_m": [0.0, 0.0],
                    "estimate_x_m": errors,
                    "estimate_y_m": [0.0, 0.0],
                    "success": successes,
                    "failure_reason": ["", ""],
                }
            )

        condition_estimates = {}
        for condition, errors, successes in [
            ("A_removed", [5.0, 10.0], [True, True]),
            ("B_measured", [1.0, 2.0], [True, True]),
            ("C_twin", [2.0, np.nan], [True, False]),
        ]:
            frame = estimates(errors, successes)
            condition_estimates[condition] = {
                "RSS": frame.copy(),
                "RTT": frame.copy(),
                "HYBRID": frame.copy(),
            }
        metrics, _ = compare_positioning_conditions(condition_estimates)
        rss = metrics.loc[metrics["branch"] == "RSS"].iloc[0]
        self.assertEqual(int(rss["n_common_successful_rps"]), 1)
        self.assertAlmostEqual(float(rss["S_measured_m"]), 4.0)
        self.assertAlmostEqual(float(rss["S_twin_m"]), 3.0)
        self.assertAlmostEqual(float(rss["contribution_error_m"]), -1.0)

        ranking_input = pd.DataFrame(
            {
                "scenario": ["apartment"] * 3,
                "heldout_AP_id": [2, 3, 4],
                "branch": ["RSS"] * 3,
                "seed": [11] * 3,
                "S_measured_m": [3.0, 2.0, 1.0],
                "S_twin_m": [1.0, 2.0, 3.0],
                "status": ["defined"] * 3,
            }
        )
        ranked, summary = compute_contribution_rankings(ranking_input)
        self.assertTrue(ranked["ranking_eligible"].all())
        self.assertEqual(summary.loc[0, "status"], "defined")
        self.assertAlmostEqual(float(summary.loc[0, "spearman_rho"]), -1.0)


if __name__ == "__main__":
    unittest.main()
