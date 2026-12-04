"""Focused scientific and execution checks for CP7 only."""

from __future__ import annotations

import unittest
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.run_cp7_heldout_ap_rss_map_synthesis import (
    PROJECT_ROOT,
    PROTECTED_PATHS,
    REFERENCE_REPO,
    load_json,
    select_cp6_rtt_estimate,
    verify_against_cp6_estimates,
    verify_config,
    verify_cp6_provenance,
    verify_protected_files,
    verify_query_predictions,
)
from positioning.heldout_map_synthesis import (
    attach_model_features,
    build_rss_conditions,
    compute_fixed_contributions_and_ranking,
    estimate_rss_conditions,
    fixed_population_membership,
    load_best_booster,
    predict_rss_links,
)
from positioning.hybrid_fusion import align_estimates, fuse_aligned
from positioning.unseen_ap_validation import prepare_cp6_data, scenario_ap_inventory


@cache
def cp7_inputs():
    config = load_json(PROJECT_ROOT / "config" / "cp7_heldout_ap_rss_map_synthesis.json")
    frozen = load_json(PROTECTED_PATHS["outputs/cp1/frozen_positioning_config.json"])
    prepared = prepare_cp6_data(REFERENCE_REPO)
    return config, frozen, prepared


def test_cp7_scope_and_protected_artifacts_are_frozen(cp7_inputs):
    config, frozen, prepared = cp7_inputs
    verify_config(config, frozen)
    verify_protected_files(config)
    assert config["scope"]["official_test_access_allowed"] is False
    assert config["scope"]["model_training_allowed"] is False
    for path in list(prepared.input_paths) + list(PROTECTED_PATHS.values()):
        resolved = Path(path).resolve()
        assert "predictions" not in [part.lower() for part in resolved.parts]
        assert "test" not in resolved.name.lower()


def test_cp6_model_provenance_excludes_every_heldout_ap(cp7_inputs):
    config, _, prepared = cp7_inputs
    inventory = scenario_ap_inventory(prepared)
    manifest = load_json(PROTECTED_PATHS["outputs/cp6/run_manifest.json"])
    training = pd.read_csv(PROTECTED_PATHS["outputs/cp6/training_runs.csv"])
    rss = verify_cp6_provenance(
        manifest,
        training,
        inventory,
        config["seeds"],
    )
    assert len(rss) == 34 * 5
    assert (rss["n_removed_fit_geometry"].astype(int) > 0).all()
    assert (rss["n_removed_early_geometry"].astype(int) > 0).all()


def test_one_saved_model_synthesizes_reference_and_query_without_measured_rss(
    cp7_inputs,
):
    config, frozen, prepared = cp7_inputs
    scenario, ap_id, seed = "apartment", 2, 11
    features = config["features"]
    reference = attach_model_features(
        prepared.rss_train,
        prepared.xgb_train_joint_geometry,
        features,
    )
    query = attach_model_features(
        prepared.rss_val,
        prepared.xgb_val_joint_geometry,
        features,
    )
    reference = reference.loc[reference["scenario"] == scenario].reset_index(drop=True)
    query = query.loc[query["scenario"] == scenario].reset_index(drop=True)
    reference_heldout = reference.loc[
        reference["AP_id_raw"].astype(int) == ap_id
    ].reset_index(drop=True)
    query_heldout = query.loc[query["AP_id_raw"].astype(int) == ap_id].reset_index(
        drop=True
    )

    training = pd.read_csv(PROTECTED_PATHS["outputs/cp6/training_runs.csv"])
    row = training.loc[
        (training["scenario"] == scenario)
        & (training["heldout_AP_id"].astype(int) == ap_id)
        & (training["seed"].astype(int) == seed)
        & (training["modality"] == "RSS")
    ].iloc[0]
    booster = load_best_booster(
        PROJECT_ROOT / row["best_model_path"],
        expected_rounds=int(row["best_iteration"]) + 1,
    )
    reference_structural, twin_reference = predict_rss_links(
        booster,
        reference_heldout,
        features,
        split="train_reference",
        seed=seed,
    )
    query_structural, twin_query = predict_rss_links(
        booster,
        query_heldout,
        features,
        split="validation_query",
        seed=seed,
    )
    assert "RSS_dBm" not in reference_structural.columns
    assert "RSS_dBm" not in query_structural.columns
    assert len(reference_structural) == len(reference_heldout)
    assert len(query_structural) == len(query_heldout)
    assert (twin_reference["RSS_source"] == "CP6_heldout_AP_model").all()
    assert (twin_query["RSS_source"] == "CP6_heldout_AP_model").all()
    assert np.allclose(
        twin_reference["RSS_dBm"],
        reference_structural.loc[
            reference_structural["positioning_usable"], "predicted_RSS_dBm"
        ],
        rtol=0.0,
        atol=0.0,
    )

    residuals = pd.read_csv(PROTECTED_PATHS["outputs/cp6/heldout_link_residuals.csv"])
    assert (
        verify_query_predictions(
            query_structural,
            residuals,
            scenario=scenario,
            ap_id=ap_id,
            seed=seed,
        )
        <= 1e-12
    )
    conditions, audit = build_rss_conditions(
        reference,
        query,
        twin_reference,
        twin_query,
        ap_id=ap_id,
    )
    assert audit["n_C_reference_measured_heldout_RSS_rows"] == 0
    assert audit["n_C_query_measured_heldout_RSS_rows"] == 0
    assert audit["n_C_reference_nonmeasured_unchanged_RSS_rows"] == 0
    assert audit["n_C_query_nonmeasured_unchanged_RSS_rows"] == 0

    validation_rps = prepared.val_rps.loc[
        prepared.val_rps["scenario"] == scenario
    ].reset_index(drop=True)
    rss_estimates = estimate_rss_conditions(
        conditions,
        validation_rps,
        k=int(frozen["rss"]["k"]),
    )
    cp6_estimates = pd.read_csv(
        PROTECTED_PATHS["outputs/cp6/positioning_estimates_per_seed.csv"]
    )
    for condition in ["A_removed", "B_measured"]:
        assert (
            verify_against_cp6_estimates(
                rss_estimates[condition],
                cp6_estimates,
                scenario=scenario,
                ap_id=ap_id,
                seed=seed,
                branch="RSS",
                condition=condition,
            )
            <= 1e-12
        )
        rtt = select_cp6_rtt_estimate(
            cp6_estimates,
            scenario,
            ap_id,
            seed,
            condition,
        )
        hybrid = fuse_aligned(
            align_estimates(rss_estimates[condition], rtt),
            float(frozen["hybrid"]["alpha_RSS"]),
        )
        assert (
            verify_against_cp6_estimates(
                hybrid,
                cp6_estimates,
                scenario=scenario,
                ap_id=ap_id,
                seed=seed,
                branch="HYBRID",
                condition=condition,
            )
            <= 1e-12
        )


def test_cross_ap_ranking_uses_one_fixed_rp_population():
    rows = []
    errors = {
        1: {"A_removed": [4.0, 3.0], "B_measured": [2.0, 2.0], "C_twin": [2.5, 2.0]},
        2: {"A_removed": [3.0, 4.0], "B_measured": [2.5, 3.0], "C_twin": [2.6, 3.1]},
    }
    for ap_id, conditions in errors.items():
        for condition, values in conditions.items():
            for rp_index, error in enumerate(values, start=1):
                rows.append(
                    {
                        "scenario": "synthetic",
                        "heldout_AP_id": ap_id,
                        "seed": 11,
                        "branch": "RSS",
                        "condition": condition,
                        "rp_key": f"rp{rp_index}",
                        "success": not (
                            ap_id == 2 and condition == "C_twin" and rp_index == 2
                        ),
                        "positioning_error_m": error,
                    }
                )
    estimates = pd.DataFrame(rows)
    membership = fixed_population_membership(estimates)
    assert membership.loc[
        membership["included_in_fixed_population"], "rp_key"
    ].tolist() == ["rp1"]
    contributions, ranking = compute_fixed_contributions_and_ranking(
        estimates,
        membership,
    )
    assert (contributions["n_fixed_population_RPs"] == 1).all()
    assert ranking["n_fixed_population_RPs"] == 1
    assert ranking["n_APs_used"] == 2
    assert ranking["status"] == "defined"


class CP7HeldoutAPMapSynthesisTests(unittest.TestCase):
    """Expose the focused CP7 checks through the project unittest protocol."""

    def test_scope_and_artifacts(self):
        test_cp7_scope_and_protected_artifacts_are_frozen(cp7_inputs())

    def test_cp6_model_provenance(self):
        test_cp6_model_provenance_excludes_every_heldout_ap(cp7_inputs())

    def test_saved_model_execution_and_sources(self):
        test_one_saved_model_synthesizes_reference_and_query_without_measured_rss(
            cp7_inputs()
        )

    def test_fixed_cross_ap_population(self):
        test_cross_ap_ranking_uses_one_fixed_rp_population()


if __name__ == "__main__":
    unittest.main()
