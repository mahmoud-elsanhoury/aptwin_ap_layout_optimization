"""Focused tests for CP8 validation-side relocation selection."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.freeze_cp8_relocation_validation_protocol import (
    PROTECTED_PATHS,
    verify_config,
    verify_no_forbidden_path,
    verify_protected_files,
)
from planning.relocation_validation_selection import (
    FEATURES_RELOCATION_COMPATIBLE,
    aggregate_candidate_repetitions,
    build_frozen_candidate_inventory,
    evaluate_on_frozen_population,
    freeze_validation_decisions,
    relocate_observed_links,
    verify_no_candidate_existing_ap_overlap,
)
from positioning.heldout_map_synthesis import attach_model_features
from positioning.relocation_compatible_validation import load_wall_geometries
from positioning.unseen_ap_validation import prepare_cp6_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_REPO = PROJECT_ROOT.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "cp8_relocation_validation_selection.json"
FROZEN_PATH = PROJECT_ROOT / "outputs" / "cp1" / "frozen_positioning_config.json"


class TestCP8RelocationValidationSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        cls.frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
        cls.prepared = prepare_cp6_data(REFERENCE_REPO)
        cls.walls = load_wall_geometries(
            PROTECTED_PATHS["reference_vector_floorplans.json"]
        )

    def test_scope_and_protected_inputs_exclude_official_test(self) -> None:
        verify_config(self.config, self.frozen)
        verify_protected_files(self.config)
        self.assertFalse(self.config["scope"]["official_test_access_allowed"])
        self.assertFalse(
            self.config["scope"]["saved_official_test_prediction_access_allowed"]
        )
        self.assertFalse(self.config["scope"]["model_training_allowed"])
        for path in self.prepared.input_paths:
            verify_no_forbidden_path(path)

    def test_complete_candidate_inventory_matches_cp8_audit(self) -> None:
        inventory = build_frozen_candidate_inventory(
            self.prepared.train_rps,
            self.prepared.val_rps,
            self.config["AP_selection"],
            self.config["candidate_domain"]["expected_support"],
        )
        expected = {
            scenario: int(values["count"])
            for scenario, values in self.config["candidate_domain"][
                "expected_support"
            ].items()
        }
        self.assertEqual(inventory.groupby("scenario").size().to_dict(), expected)
        self.assertEqual(len(inventory), 846)
        self.assertEqual(int(inventory["candidate_evaluation_authorized"].sum()), 818)
        verify_no_candidate_existing_ap_overlap(
            inventory,
            pd.concat(
                [self.prepared.rss_train, self.prepared.rss_val],
                ignore_index=True,
            ),
        )

    def test_candidate_features_reproduce_origin_and_ignore_targets(self) -> None:
        features = attach_model_features(
            self.prepared.rss_train,
            self.prepared.xgb_train_joint_geometry,
            FEATURES_RELOCATION_COMPATIBLE,
        )
        heldout = features.loc[
            (features["scenario"] == "apartment")
            & (features["AP_id_raw"].astype(int) == 5)
        ].reset_index(drop=True)
        regenerated = relocate_observed_links(
            heldout,
            candidate_x_grid=13.4,
            candidate_y_grid=6.0,
            walls_by_scenario=self.walls,
        )
        np.testing.assert_allclose(
            regenerated[FEATURES_RELOCATION_COMPATIBLE].to_numpy(dtype=float),
            heldout[FEATURES_RELOCATION_COMPATIBLE].to_numpy(dtype=float),
            rtol=0.0,
            atol=1e-12,
        )

        changed_targets = heldout.copy()
        changed_targets["AP_id_raw"] = 999
        changed_targets["RSS_dBm"] = 12345.0
        first = relocate_observed_links(
            heldout,
            candidate_x_grid=1.0,
            candidate_y_grid=1.0,
            walls_by_scenario=self.walls,
        )
        second = relocate_observed_links(
            changed_targets,
            candidate_x_grid=1.0,
            candidate_y_grid=1.0,
            walls_by_scenario=self.walls,
        )
        np.testing.assert_allclose(
            first[FEATURES_RELOCATION_COMPATIBLE].to_numpy(dtype=float),
            second[FEATURES_RELOCATION_COMPATIBLE].to_numpy(dtype=float),
            rtol=0.0,
            atol=0.0,
        )

    def test_candidate_failure_does_not_shrink_frozen_population(self) -> None:
        estimates = pd.DataFrame(
            {
                "scenario": ["synthetic", "synthetic"],
                "rp_key": ["rp1", "rp2"],
                "true_x_m": [0.0, 0.0],
                "true_y_m": [0.0, 0.0],
                "estimate_x_m": [3.0, 0.0],
                "estimate_y_m": [4.0, 0.0],
                "success": [True, True],
                "failure_reason": ["", ""],
            }
        )
        metrics, selected, failures = evaluate_on_frozen_population(
            estimates,
            {"rp1", "rp2"},
        )
        self.assertEqual(metrics["status"], "defined")
        self.assertAlmostEqual(metrics["RMSE_m"], np.sqrt(12.5))
        self.assertEqual(len(selected), 2)
        self.assertTrue(failures.empty)

        estimates.loc[1, ["estimate_x_m", "estimate_y_m"]] = np.nan
        estimates.loc[1, "success"] = False
        estimates.loc[1, "failure_reason"] = "solver_failure"
        metrics, selected, failures = evaluate_on_frozen_population(
            estimates,
            {"rp1", "rp2"},
        )
        self.assertEqual(metrics["status"], "unavailable_failure_on_frozen_population")
        self.assertTrue(np.isnan(metrics["RMSE_m"]))
        self.assertEqual(metrics["n_frozen_population_RPs"], 2)
        self.assertEqual(len(selected), 2)
        self.assertEqual(failures["rp_key"].tolist(), ["rp2"])

    def test_multiseed_aggregation_requires_every_fixed_seed(self) -> None:
        rows = []
        for seed, rmse in zip([11, 22, 33, 44, 55], [1, 2, 3, 4, 5]):
            rows.append(self._candidate_metric(seed, rmse, "defined"))
        complete = aggregate_candidate_repetitions(pd.DataFrame(rows))
        self.assertEqual(complete.loc[0, "status"], "defined")
        self.assertEqual(float(complete.loc[0, "RMSE_m_mean"]), 3.0)
        self.assertAlmostEqual(float(complete.loc[0, "RMSE_m_std"]), np.sqrt(2.5))

        incomplete = aggregate_candidate_repetitions(pd.DataFrame(rows[:-1]))
        self.assertEqual(incomplete.loc[0, "status"], "unavailable")
        self.assertTrue(np.isnan(incomplete.loc[0, "RMSE_m_mean"]))

    def test_decision_uses_unique_exact_improvement_over_twin_origin(self) -> None:
        selections = [
            {
                "scenario": "scenario_a",
                "status": "selected_unique_measured_validation_minimum",
                "AP_id_raw": 2,
            },
            {
                "scenario": "scenario_tie",
                "status": "unavailable_exact_measured_validation_tie",
                "AP_id_raw": None,
            },
        ]
        controls = pd.DataFrame(
            [
                self._control("scenario_a", "measured_status_quo", 1.2, 0.0),
                self._control("scenario_a", "twin_origin", 1.0, 0.1),
            ]
        )
        candidates = pd.DataFrame(
            [
                self._candidate_summary("scenario_a", "c1", 0.9),
                self._candidate_summary("scenario_a", "c2", 1.1),
            ]
        )
        decisions = freeze_validation_decisions(candidates, controls, selections)
        chosen = decisions.loc[decisions["scenario"] == "scenario_a"].iloc[0]
        self.assertEqual(chosen["selected_candidate_id"], "c1")
        self.assertEqual(
            chosen["decision_status"],
            "selected_unique_defined_improvement",
        )
        unavailable = decisions.loc[decisions["scenario"] == "scenario_tie"].iloc[0]
        self.assertEqual(unavailable["decision_status"], "unavailable_AP_selection")

        tied = pd.concat(
            [
                candidates,
                pd.DataFrame([self._candidate_summary("scenario_a", "c3", 0.9)]),
            ],
            ignore_index=True,
        )
        tied_decision = freeze_validation_decisions(tied, controls, selections).iloc[0]
        self.assertEqual(
            tied_decision["decision_status"],
            "no_relocation_genuine_minimum_tie",
        )

    @staticmethod
    def _candidate_metric(seed: int, rmse: float, status: str) -> dict:
        return {
            "scenario": "scenario_a",
            "candidate_id": "c1",
            "candidate_x_grid": 1.0,
            "candidate_y_grid": 2.0,
            "candidate_x_m": 0.5,
            "candidate_y_m": 1.0,
            "seed": seed,
            "n_failed_RPs": 0,
            "RMSE_m": rmse,
            "status": status,
        }

    @staticmethod
    def _candidate_summary(scenario: str, candidate: str, rmse: float) -> dict:
        return {
            "scenario": scenario,
            "candidate_id": candidate,
            "candidate_x_grid": 1.0,
            "candidate_y_grid": 2.0,
            "candidate_x_m": 0.5,
            "candidate_y_m": 1.0,
            "RMSE_m_mean": rmse,
            "RMSE_m_std": 0.1,
            "status": "defined",
        }

    @staticmethod
    def _control(scenario: str, control: str, mean: float, std: float) -> dict:
        return {
            "scenario": scenario,
            "control": control,
            "RMSE_m_mean": mean,
            "RMSE_m_std": std,
        }


if __name__ == "__main__":
    unittest.main()
