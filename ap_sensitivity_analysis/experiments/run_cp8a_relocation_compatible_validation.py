# ============================================================
# experiments/run_cp8a_relocation_compatible_validation.py
# ------------------------------------------------------------
# Purpose:
# - Retrain the frozen held-out-AP wall-context XGBoost path after removing
#   only the two raw AP-identity LOS inputs that cannot be generated for a
#   virtual AP coordinate.
# - Validate measurement fidelity and frozen hybrid positioning contribution.
#
# Scientific protocol:
# - Use training/validation data only and reject test/prediction paths.
# - Preserve CP6 joint-valid geometry fitting, holdout, seeds, parameters,
#   early stopping, and lack of sample weighting.
# - Synthesize held-out RSS at reference and validation-query RPs and RTT at
#   validation-query RPs on the observed structural link domain.
# ============================================================

"""Validate relocation-compatible predictions for held-out APs."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import xgboost

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_REPO = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from positioning.heldout_map_synthesis import (  # noqa: E402
    aggregate_contributions,
    aggregate_rankings,
    attach_model_features,
    compute_fixed_contributions_and_ranking,
    fixed_population_membership,
    load_best_booster,
)
from positioning.relocation_compatible_validation import (  # noqa: E402
    FEATURES_RELOCATION_COMPATIBLE,
    FEATURE_INPUT_COLUMNS,
    MODEL_SOURCE,
    REMOVED_RAW_LOS_FEATURES,
    build_positioning_conditions,
    compute_relocation_compatible_features,
    load_wall_geometries,
    observed_link_keys,
    predict_observed_heldout_links,
    verify_saved_feature_reproduction,
)
from positioning.unseen_ap_validation import (  # noqa: E402
    aggregate_measurement_fidelity,
    aggregate_positioning_contribution,
    build_residual_rows,
    compare_positioning_conditions,
    fit_frozen_xgb,
    prepare_cp6_data,
    residual_rmse,
    run_frozen_positioning_branches,
    scenario_ap_inventory,
    split_heldout_ap,
)


# ============================================================
# Section 1 - Frozen configuration and provenance
# ============================================================

PROTECTED_PATHS = {
    "reference_training/train_xgboost.py": REFERENCE_REPO
    / "training"
    / "train_xgboost.py",
    "reference_training/common_training.py": REFERENCE_REPO
    / "training"
    / "common_training.py",
    "reference_row_train_wall_context.csv": REFERENCE_REPO
    / "output_csvs"
    / "processed_features"
    / "row_train_wall_context.csv",
    "reference_row_val_wall_context.csv": REFERENCE_REPO
    / "output_csvs"
    / "processed_features"
    / "row_val_wall_context.csv",
    "reference_geometry_train_wall_context.csv": REFERENCE_REPO
    / "output_csvs"
    / "processed_features"
    / "geometry_train_wall_context.csv",
    "reference_geometry_val_wall_context.csv": REFERENCE_REPO
    / "output_csvs"
    / "processed_features"
    / "geometry_val_wall_context.csv",
    "reference_floorplan_feature_generator.py": REFERENCE_REPO
    / "floorplan_images"
    / "build_wall_features.py",
    "reference_vector_floorplans.json": REFERENCE_REPO
    / "floorplan_images"
    / "corrected"
    / "vector_floorplans_with_internal_walls.json",
    "outputs/cp1/frozen_positioning_config.json": PROJECT_ROOT
    / "outputs"
    / "cp1"
    / "frozen_positioning_config.json",
    "positioning/data_preparation.py": PROJECT_ROOT
    / "positioning"
    / "data_preparation.py",
    "positioning/rss_knn.py": PROJECT_ROOT / "positioning" / "rss_knn.py",
    "positioning/rtt_multilateration.py": PROJECT_ROOT
    / "positioning"
    / "rtt_multilateration.py",
    "positioning/hybrid_fusion.py": PROJECT_ROOT
    / "positioning"
    / "hybrid_fusion.py",
    "positioning/metrics.py": PROJECT_ROOT / "positioning" / "metrics.py",
    "positioning/unseen_ap_validation.py": PROJECT_ROOT
    / "positioning"
    / "unseen_ap_validation.py",
    "positioning/heldout_map_synthesis.py": PROJECT_ROOT
    / "positioning"
    / "heldout_map_synthesis.py",
}


def log(message: str) -> None:
    print(f"[cp8a_relocation_compatible] {message}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def verify_protected_files(config: dict[str, Any]) -> dict[str, str]:
    expected = config["protected_sha256"]
    if set(expected) != set(PROTECTED_PATHS):
        raise RuntimeError("CP8A protected-file set does not match the runner")
    observed: dict[str, str] = {}
    for label, path in PROTECTED_PATHS.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        observed[label] = sha256_file(path)
        if observed[label] != str(expected[label]).lower():
            raise RuntimeError(f"Frozen/protected hash mismatch: {label}")
    return observed


def verify_no_forbidden_path(path: Path) -> None:
    resolved = Path(path).resolve()
    lower_parts = [part.lower() for part in resolved.parts]
    if "predictions" in lower_parts or "test" in resolved.name.lower():
        raise RuntimeError(f"CP8A forbids this input path: {resolved}")


def verify_config(config: dict[str, Any], frozen: dict[str, Any]) -> None:
    expected_scope = {
        "allowed_splits": ["train", "validation"],
        "official_test_access_allowed": False,
        "saved_prediction_access_allowed": False,
        "relocation_allowed": False,
        "candidate_generation_allowed": False,
        "candidate_scoring_allowed": False,
    }
    if config["scope"] != expected_scope:
        raise RuntimeError("CP8A scientific scope changed")
    training = config["training"]
    if training["features"] != FEATURES_RELOCATION_COMPATIBLE:
        raise RuntimeError("Relocation-compatible feature schema/order changed")
    if training["removed_features"] != REMOVED_RAW_LOS_FEATURES:
        raise RuntimeError("CP8A must remove only LOS_flag and LOS_known")
    if training["feature_inputs"] != FEATURE_INPUT_COLUMNS + [
        "vector_floorplan_walls"
    ]:
        raise RuntimeError("Relocation feature inputs changed")
    if training["seeds"] != [11, 22, 33, 44, 55]:
        raise RuntimeError("CP8A seed repetitions changed")
    frozen_training = {
        "source_population": "original_joint_valid_wall_context_rows",
        "fit_level": "AP_RP_geometry",
        "aggregation_before_fit": True,
        "aggregation_before_early_stopping": True,
        "sample_weighting": "none_original_unweighted_xgb_wall_context",
    }
    for key, expected in frozen_training.items():
        if training[key] != expected:
            raise RuntimeError(f"Frozen training semantic changed: {key}")
    expected_parameters = {
        "n_estimators": 700,
        "max_depth": 6,
        "learning_rate": 0.03,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "objective": "reg:squarederror",
        "n_jobs": -1,
        "eval_metric": "rmse",
        "early_stopping_rounds": 30,
    }
    if training["xgb_parameters"] != expected_parameters:
        raise RuntimeError("Frozen XGBoost parameters changed")
    if config["positioning"]["reported_branch"] != "HYBRID":
        raise RuntimeError("CP8A must report only the frozen hybrid branch")
    if frozen["rss"]["method"] != "knn" or int(frozen["rss"]["k"]) != 21:
        raise RuntimeError("Frozen CP1 RSS method changed")
    if frozen["rtt"]["loss"] != "linear":
        raise RuntimeError("Frozen CP1 RTT method changed")
    alpha = float(frozen["hybrid"]["alpha_RSS"])
    if not np.isclose(alpha, 0.033663064739976226, rtol=0.0, atol=1e-15):
        raise RuntimeError("Frozen CP1 hybrid alpha changed")


def run_signature(
    config_path: Path,
    protected_hashes: dict[str, str],
    implementation_hashes: dict[str, str],
) -> str:
    payload = {
        "config_sha256": sha256_file(config_path),
        "protected_sha256": protected_hashes,
        "implementation_sha256": implementation_hashes,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


# ============================================================
# Section 2 - Preflight and completed-run shards
# ============================================================


def verify_feature_generation(prepared, config: dict[str, Any]) -> pd.DataFrame:
    wall_path = PROTECTED_PATHS["reference_vector_floorplans.json"]
    walls = load_wall_geometries(wall_path)
    rows: list[dict[str, Any]] = []
    tolerance = float(
        config["feature_generation"]["reproduction_absolute_tolerance"]
    )
    for split, frame in [
        ("train", prepared.xgb_train_joint_geometry),
        ("validation", prepared.xgb_val_joint_geometry),
    ]:
        recomputed = compute_relocation_compatible_features(frame, walls)
        differences = verify_saved_feature_reproduction(
            frame,
            recomputed,
            tolerance=tolerance,
        )
        for feature, maximum in differences.items():
            rows.append(
                {
                    "split": split,
                    "feature": feature,
                    "n_geometry_rows": int(len(frame)),
                    "maximum_absolute_difference": maximum,
                    "absolute_tolerance": tolerance,
                    "reproduced_within_tolerance": maximum <= tolerance,
                    "arbitrary_coordinate_generatable": True,
                    "inputs": ";".join(config["training"]["feature_inputs"]),
                }
            )
    return pd.DataFrame(rows)


def run_stem(scenario: str, ap_id: int, seed: int, modality: str) -> str:
    return f"{scenario}_AP{int(ap_id)}_seed{int(seed)}_{modality.lower()}"


def save_best_booster(path: Path, fitted) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fitted.model.get_booster()[: fitted.best_iteration + 1].save_model(path)


def train_or_load_modality(
    *,
    prepared,
    config: dict[str, Any],
    output_dir: Path,
    signature: str,
    scenario: str,
    ap_id: int,
    seed: int,
    modality: str,
    resume: bool,
) -> tuple[dict[str, Any], pd.DataFrame]:
    stem = run_stem(scenario, ap_id, seed, modality)
    shard_dir = output_dir / "run_shards"
    model_dir = output_dir / "models"
    record_path = shard_dir / f"{stem}_training.json"
    residual_path = shard_dir / f"{stem}_residuals.csv"
    history_path = shard_dir / f"{stem}_history.csv"
    model_path = model_dir / f"{stem}_best.ubj"
    paths = [record_path, residual_path, history_path, model_path]
    if resume and all(path.is_file() for path in paths):
        record = load_json(record_path)
        if record.get("run_signature") != signature:
            raise RuntimeError(f"Incompatible training shard: {record_path}")
        return record, pd.read_csv(residual_path)

    target = config["training"]["targets"][modality]
    evaluation_source = prepared.rss_val if modality == "RSS" else prepared.rtt_val
    fitting, early_stopping, evaluation = split_heldout_ap(
        prepared.xgb_train_joint_geometry,
        prepared.xgb_val_joint_geometry,
        scenario,
        ap_id,
        evaluation_source,
    )
    removed_fit = len(prepared.xgb_train_joint_geometry) - len(fitting)
    removed_early = len(prepared.xgb_val_joint_geometry) - len(early_stopping)
    if removed_fit <= 0 or removed_early <= 0:
        raise RuntimeError(f"Held-out AP is unavailable: {scenario}/AP{ap_id}")
    if evaluation.empty:
        raise RuntimeError(
            f"Held-out AP has no valid {modality} validation geometry"
        )
    fitted = fit_frozen_xgb(
        fitting,
        early_stopping,
        evaluation,
        target=target,
        features=config["training"]["features"],
        base_parameters=config["training"]["xgb_parameters"],
        seed=seed,
    )
    residuals = build_residual_rows(
        evaluation,
        fitted.predictions,
        scenario=scenario,
        ap_id=ap_id,
        seed=seed,
        modality=modality,
    )
    rmse, n_finite = residual_rmse(residuals)
    predictions = residuals["predicted_value"].to_numpy(dtype=float)
    sentinel_usable = (
        np.isfinite(predictions) & (predictions > -200.0)
        if modality == "RSS"
        else np.isfinite(predictions) & (predictions < 100.0)
    )
    solver_usable = (
        sentinel_usable & (predictions > 0.0)
        if modality == "RTT"
        else sentinel_usable
    )
    record = {
        "run_signature": signature,
        "scenario": scenario,
        "heldout_AP_id": int(ap_id),
        "seed": int(seed),
        "modality": modality,
        "target": target,
        "unit": "dBm" if modality == "RSS" else "m",
        "model_family": "XGBRegressor",
        "representation": "relocation_compatible_wall_context_geometry",
        "features": config["training"]["features"],
        "removed_features": config["training"]["removed_features"],
        "source_population": "original_joint_valid_wall_context_rows",
        "fitting_level": "AP_RP_geometry_after_runtime_aggregation",
        "sample_weighting": "none",
        "n_fit_geometry_before_holdout": int(
            len(prepared.xgb_train_joint_geometry)
        ),
        "n_early_geometry_before_holdout": int(
            len(prepared.xgb_val_joint_geometry)
        ),
        "n_fit_geometry_after_holdout": int(len(fitting)),
        "n_early_geometry_after_holdout": int(len(early_stopping)),
        "n_removed_fit_geometry": int(removed_fit),
        "n_removed_early_geometry": int(removed_early),
        "n_holdout_links": int(len(residuals)),
        "n_finite_evaluated_links": int(n_finite),
        "n_nonfinite_predictions": int(len(residuals) - n_finite),
        "n_positioning_sentinel_usable_predictions": int(sentinel_usable.sum()),
        "n_positioning_solver_usable_predictions": int(solver_usable.sum()),
        "RMSE": float(rmse) if np.isfinite(rmse) else None,
        "best_validation_RMSE": float(fitted.best_validation_rmse),
        "best_iteration": int(fitted.best_iteration),
        "stopping_iteration": int(fitted.stopping_iteration),
        "n_history_iterations": int(len(fitted.validation_rmse_history)),
        "status": "complete" if n_finite else "unavailable_no_finite_predictions",
        "best_model_path": str(model_path.relative_to(PROJECT_ROOT)),
        "history_path": str(history_path.relative_to(PROJECT_ROOT)),
        "residual_path": str(residual_path.relative_to(PROJECT_ROOT)),
    }
    shard_dir.mkdir(parents=True, exist_ok=True)
    save_best_booster(model_path, fitted)
    pd.DataFrame(
        {
            "iteration": np.arange(len(fitted.validation_rmse_history), dtype=int),
            "validation_RMSE": fitted.validation_rmse_history,
        }
    ).to_csv(history_path, index=False)
    residuals.to_csv(residual_path, index=False)
    save_json(record_path, record)
    return record, residuals


def select_inventory(
    inventory: pd.DataFrame,
    diagnostic_scenario: str | None,
    diagnostic_ap: int | None,
) -> pd.DataFrame:
    if diagnostic_scenario is None and diagnostic_ap is None:
        return inventory
    if diagnostic_scenario is None or diagnostic_ap is None:
        raise ValueError("Diagnostic run requires both --scenario and --ap")
    selected = inventory.loc[
        (inventory["scenario"] == diagnostic_scenario)
        & (inventory["AP_id_raw"].astype(int) == int(diagnostic_ap))
    ].reset_index(drop=True)
    if len(selected) != 1:
        raise ValueError(
            f"Unknown scenario-scoped AP: {diagnostic_scenario}/AP{diagnostic_ap}"
        )
    return selected


def verify_prediction_matches_residuals(
    structural: pd.DataFrame,
    residuals: pd.DataFrame,
) -> float:
    merged = structural.merge(
        residuals[["scenario", "rp_key", "AP_id_raw", "predicted_value"]],
        on=["scenario", "rp_key", "AP_id_raw"],
        how="outer",
        suffixes=("_direct", "_residual"),
        validate="one_to_one",
        indicator=True,
    )
    if not (merged["_merge"] == "both").all():
        raise RuntimeError("Direct query prediction domain differs from residuals")
    finite = np.isfinite(merged["predicted_value_direct"]) & np.isfinite(
        merged["predicted_value_residual"]
    )
    if not (
        np.isfinite(merged["predicted_value_direct"])
        == np.isfinite(merged["predicted_value_residual"])
    ).all():
        raise RuntimeError("Direct/residual prediction finiteness differs")
    differences = np.abs(
        merged.loc[finite, "predicted_value_direct"].to_numpy(dtype=float)
        - merged.loc[finite, "predicted_value_residual"].to_numpy(dtype=float)
    )
    maximum = float(differences.max()) if len(differences) else 0.0
    if maximum > 1e-12:
        raise RuntimeError(f"Direct/residual prediction mismatch: {maximum}")
    return maximum


def position_or_load(
    *,
    prepared,
    config: dict[str, Any],
    frozen: dict[str, Any],
    output_dir: Path,
    signature: str,
    scenario: str,
    ap_id: int,
    seed: int,
    records: dict[str, dict[str, Any]],
    residuals: dict[str, pd.DataFrame],
    rss_reference_features: pd.DataFrame,
    rss_query_features: pd.DataFrame,
    resume: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    stem = f"{scenario}_AP{ap_id}_seed{seed}"
    shard_dir = output_dir / "positioning_shards"
    paths = {
        "metrics": shard_dir / f"{stem}_metrics.csv",
        "estimates": shard_dir / f"{stem}_estimates.csv",
        "structural": shard_dir / f"{stem}_synthesized_links.csv",
        "audit": shard_dir / f"{stem}_audit.csv",
        "metadata": shard_dir / f"{stem}_metadata.json",
    }
    if resume and all(path.is_file() for path in paths.values()):
        metadata = load_json(paths["metadata"])
        if metadata.get("run_signature") != signature:
            raise RuntimeError(f"Incompatible positioning shard: {paths['metadata']}")
        return (
            pd.read_csv(paths["metrics"]),
            pd.read_csv(paths["estimates"]),
            pd.read_csv(paths["structural"]),
            pd.read_csv(paths["audit"]),
        )

    features = config["training"]["features"]
    scenario_rps = prepared.val_rps.loc[
        prepared.val_rps["scenario"] == scenario
    ].reset_index(drop=True)
    reference_all = rss_reference_features.loc[
        rss_reference_features["scenario"] == scenario
    ].reset_index(drop=True)
    rss_query_all = rss_query_features.loc[
        rss_query_features["scenario"] == scenario
    ].reset_index(drop=True)
    rtt_query_all = prepared.rtt_val.loc[
        prepared.rtt_val["scenario"] == scenario
    ].reset_index(drop=True)
    reference_heldout = reference_all.loc[
        reference_all["AP_id_raw"].astype(int) == int(ap_id)
    ].reset_index(drop=True)
    rss_query_heldout = rss_query_all.loc[
        rss_query_all["AP_id_raw"].astype(int) == int(ap_id)
    ].reset_index(drop=True)
    rtt_query_heldout = rtt_query_all.loc[
        rtt_query_all["AP_id_raw"].astype(int) == int(ap_id)
    ].reset_index(drop=True)
    boosters = {
        modality: load_best_booster(
            PROJECT_ROOT / records[modality]["best_model_path"],
            expected_rounds=int(records[modality]["best_iteration"]) + 1,
        )
        for modality in ["RSS", "RTT"]
    }
    reference_structural, twin_reference = predict_observed_heldout_links(
        boosters["RSS"],
        reference_heldout,
        features,
        modality="RSS",
        split="train_reference",
        seed=seed,
    )
    rss_structural, twin_rss_query = predict_observed_heldout_links(
        boosters["RSS"],
        rss_query_heldout,
        features,
        modality="RSS",
        split="validation_query",
        seed=seed,
    )
    rtt_structural, twin_rtt_query = predict_observed_heldout_links(
        boosters["RTT"],
        rtt_query_heldout,
        features,
        modality="RTT",
        split="validation_query",
        seed=seed,
    )
    structural_domains_match = {
        "reference_RSS": observed_link_keys(reference_structural)
        == observed_link_keys(reference_heldout),
        "query_RSS": observed_link_keys(rss_structural)
        == observed_link_keys(rss_query_heldout),
        "query_RTT": observed_link_keys(rtt_structural)
        == observed_link_keys(rtt_query_heldout),
    }
    if not all(structural_domains_match.values()):
        raise RuntimeError("Synthesized structural domain differs from observed links")
    query_differences = {
        "RSS": verify_prediction_matches_residuals(
            rss_structural,
            residuals["RSS"],
        ),
        "RTT": verify_prediction_matches_residuals(
            rtt_structural,
            residuals["RTT"],
        ),
    }
    conditions, source_audit = build_positioning_conditions(
        reference_all,
        rss_query_all,
        rtt_query_all,
        twin_reference,
        twin_rss_query,
        twin_rtt_query,
        ap_id=ap_id,
    )
    condition_estimates = {
        condition: run_frozen_positioning_branches(
            reference,
            rss_query,
            rtt_query,
            scenario_rps,
            frozen,
        )
        for condition, (reference, rss_query, rtt_query) in conditions.items()
    }
    metrics, estimates = compare_positioning_conditions(condition_estimates)
    metrics = metrics.loc[metrics["branch"] == "HYBRID"].copy()
    estimates = estimates.loc[estimates["branch"] == "HYBRID"].copy()
    metrics.insert(0, "seed", int(seed))
    metrics.insert(0, "heldout_AP_id", int(ap_id))
    metrics.insert(0, "scenario", scenario)
    estimates = estimates.rename(columns={"scenario": "rp_scenario"})
    estimates.insert(0, "seed", int(seed))
    estimates.insert(0, "heldout_AP_id", int(ap_id))
    estimates.insert(0, "scenario", scenario)
    structural = pd.concat(
        [reference_structural, rss_structural, rtt_structural],
        ignore_index=True,
    )
    structural.insert(1, "heldout_AP_id", int(ap_id))
    audit = pd.DataFrame(
        [
            {
                "scenario": scenario,
                "heldout_AP_id": int(ap_id),
                "seed": int(seed),
                **{
                    f"{label}_structural_domain_match": value
                    for label, value in structural_domains_match.items()
                },
                "max_abs_RSS_query_prediction_difference_vs_residual": (
                    query_differences["RSS"]
                ),
                "max_abs_RTT_query_prediction_difference_vs_residual": (
                    query_differences["RTT"]
                ),
                "n_reference_RSS_nonfinite": int(
                    (~reference_structural["prediction_finite"].astype(bool)).sum()
                ),
                "n_reference_RSS_positioning_unusable": int(
                    (~reference_structural["positioning_usable"].astype(bool)).sum()
                ),
                "n_query_RSS_nonfinite": int(
                    (~rss_structural["prediction_finite"].astype(bool)).sum()
                ),
                "n_query_RSS_positioning_unusable": int(
                    (~rss_structural["positioning_usable"].astype(bool)).sum()
                ),
                "n_query_RTT_nonfinite": int(
                    (~rtt_structural["prediction_finite"].astype(bool)).sum()
                ),
                "n_query_RTT_sentinel_unusable": int(
                    (~rtt_structural["positioning_usable"].astype(bool)).sum()
                ),
                "n_query_RTT_nonpositive": int(
                    (
                        rtt_structural["prediction_finite"].astype(bool)
                        & (rtt_structural["predicted_value"] <= 0.0)
                    ).sum()
                ),
                **source_audit,
            }
        ]
    )
    shard_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(paths["metrics"], index=False)
    estimates.to_csv(paths["estimates"], index=False)
    structural.to_csv(paths["structural"], index=False)
    audit.to_csv(paths["audit"], index=False)
    save_json(
        paths["metadata"],
        {
            "run_signature": signature,
            "scenario": scenario,
            "heldout_AP_id": int(ap_id),
            "seed": int(seed),
            "prediction_source": MODEL_SOURCE,
        },
    )
    return metrics, estimates, structural, audit


# ============================================================
# Section 3 - Experiment and outputs
# ============================================================


def write_outputs(
    output_dir: Path,
    feature_audit: pd.DataFrame,
    training_records: list[dict[str, Any]],
    residual_frames: list[pd.DataFrame],
    contribution_frames: list[pd.DataFrame],
    estimate_frames: list[pd.DataFrame],
    structural_frames: list[pd.DataFrame],
    audit_frames: list[pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    training = pd.DataFrame(training_records).sort_values(
        ["scenario", "heldout_AP_id", "seed", "modality"]
    )
    residuals = pd.concat(residual_frames, ignore_index=True).sort_values(
        ["heldout_scenario", "heldout_AP_id", "seed", "modality", "rp_key"]
    )
    contributions = pd.concat(contribution_frames, ignore_index=True).sort_values(
        ["scenario", "heldout_AP_id", "seed", "branch"]
    )
    estimates = pd.concat(estimate_frames, ignore_index=True).sort_values(
        ["scenario", "heldout_AP_id", "seed", "condition", "rp_key"]
    )
    measurement = training[
        [
            "scenario",
            "heldout_AP_id",
            "seed",
            "modality",
            "unit",
            "RMSE",
            "n_holdout_links",
            "n_finite_evaluated_links",
            "n_nonfinite_predictions",
            "n_positioning_sentinel_usable_predictions",
            "n_positioning_solver_usable_predictions",
            "status",
        ]
    ].copy()

    memberships: list[pd.DataFrame] = []
    fixed_contributions: list[pd.DataFrame] = []
    ranking_rows: list[dict[str, Any]] = []
    for _, group in estimates.groupby(["scenario", "seed", "branch"], sort=True):
        membership = fixed_population_membership(group)
        fixed, ranking = compute_fixed_contributions_and_ranking(group, membership)
        memberships.append(membership)
        fixed_contributions.append(fixed)
        ranking_rows.append(ranking)
    fixed = pd.concat(fixed_contributions, ignore_index=True).sort_values(
        ["scenario", "heldout_AP_id", "seed", "branch"]
    )
    rankings = pd.DataFrame(ranking_rows).sort_values(
        ["scenario", "seed", "branch"]
    )
    tables = {
        "feature_reproduction_audit.csv": feature_audit,
        "training_runs.csv": training,
        "heldout_validation_residuals.csv": residuals,
        "measurement_fidelity_per_seed.csv": measurement,
        "measurement_fidelity_multiseed.csv": aggregate_measurement_fidelity(
            measurement
        ),
        "synthesized_observed_links.csv": pd.concat(
            structural_frames,
            ignore_index=True,
        ).sort_values(
            ["scenario", "heldout_AP_id", "seed", "split", "modality", "rp_key"]
        ),
        "condition_source_and_domain_audit.csv": pd.concat(
            audit_frames,
            ignore_index=True,
        ).sort_values(["scenario", "heldout_AP_id", "seed"]),
        "hybrid_positioning_contribution_per_seed.csv": contributions,
        "hybrid_positioning_contribution_multiseed.csv": (
            aggregate_positioning_contribution(contributions)
        ),
        "hybrid_positioning_estimates_per_seed.csv": estimates,
        "fixed_population_membership_per_seed.csv": pd.concat(
            memberships,
            ignore_index=True,
        ).sort_values(["scenario", "seed", "branch", "rp_key"]),
        "fixed_population_contributions_and_ranks_per_seed.csv": fixed,
        "fixed_population_contribution_multiseed.csv": aggregate_contributions(
            fixed
        ),
        "ranking_fidelity_per_seed.csv": rankings,
        "ranking_fidelity_multiseed.csv": aggregate_rankings(rankings),
    }
    for filename, frame in tables.items():
        frame.to_csv(output_dir / filename, index=False)
    return tables


def run(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    config_path = Path(args.config).resolve()
    config = load_json(config_path)
    protected_hashes = verify_protected_files(config)
    frozen = load_json(PROTECTED_PATHS["outputs/cp1/frozen_positioning_config.json"])
    verify_config(config, frozen)
    implementation_hashes = {
        "experiments/run_cp8a_relocation_compatible_validation.py": sha256_file(
            Path(__file__)
        ),
        "positioning/relocation_compatible_validation.py": sha256_file(
            PROJECT_ROOT / "positioning" / "relocation_compatible_validation.py"
        ),
    }
    signature = run_signature(config_path, protected_hashes, implementation_hashes)

    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists() and not args.resume:
        raise FileExistsError(
            f"Output exists; use --resume or an empty path: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    log("Loading joint-valid train/validation data and running feature preflight...")
    prepared = prepare_cp6_data(REFERENCE_REPO)
    for path in prepared.input_paths:
        verify_no_forbidden_path(path)
    feature_audit = verify_feature_generation(prepared, config)
    inventory = select_inventory(
        scenario_ap_inventory(prepared),
        args.scenario,
        args.ap,
    )
    seeds = list(config["training"]["seeds"])
    if args.seed is not None:
        if int(args.seed) not in seeds:
            raise ValueError(f"Diagnostic seed is not approved: {args.seed}")
        seeds = [int(args.seed)]
    diagnostic = args.scenario is not None or args.seed is not None
    log(
        f"Starting {'diagnostic' if diagnostic else 'full'} validation: "
        f"{len(inventory)} APs x {len(seeds)} seeds x 2 modalities"
    )

    features = config["training"]["features"]
    rss_reference_features = attach_model_features(
        prepared.rss_train,
        prepared.xgb_train_joint_geometry,
        features,
    )
    rss_query_features = attach_model_features(
        prepared.rss_val,
        prepared.xgb_val_joint_geometry,
        features,
    )
    training_records: list[dict[str, Any]] = []
    residual_frames: list[pd.DataFrame] = []
    contribution_frames: list[pd.DataFrame] = []
    estimate_frames: list[pd.DataFrame] = []
    structural_frames: list[pd.DataFrame] = []
    audit_frames: list[pd.DataFrame] = []
    total = len(inventory) * len(seeds)
    completed = 0
    for ap in inventory.itertuples(index=False):
        scenario = str(ap.scenario)
        ap_id = int(ap.AP_id_raw)
        for seed in seeds:
            completed += 1
            log(f"[{completed}/{total}] {scenario}/AP{ap_id}, seed={seed}")
            record_by_modality: dict[str, dict[str, Any]] = {}
            residual_by_modality: dict[str, pd.DataFrame] = {}
            for modality in ["RSS", "RTT"]:
                record, residual = train_or_load_modality(
                    prepared=prepared,
                    config=config,
                    output_dir=output_dir,
                    signature=signature,
                    scenario=scenario,
                    ap_id=ap_id,
                    seed=int(seed),
                    modality=modality,
                    resume=args.resume,
                )
                training_records.append(record)
                residual_frames.append(residual)
                record_by_modality[modality] = record
                residual_by_modality[modality] = residual
            metrics, estimates, structural, audit = position_or_load(
                prepared=prepared,
                config=config,
                frozen=frozen,
                output_dir=output_dir,
                signature=signature,
                scenario=scenario,
                ap_id=ap_id,
                seed=int(seed),
                records=record_by_modality,
                residuals=residual_by_modality,
                rss_reference_features=rss_reference_features,
                rss_query_features=rss_query_features,
                resume=args.resume,
            )
            contribution_frames.append(metrics)
            estimate_frames.append(estimates)
            structural_frames.append(structural)
            audit_frames.append(audit)

    tables = write_outputs(
        output_dir,
        feature_audit,
        training_records,
        residual_frames,
        contribution_frames,
        estimate_frames,
        structural_frames,
        audit_frames,
    )
    manifest = {
        "checkpoint": "8A",
        "experiment": config["experiment"],
        "status": "diagnostic_only" if diagnostic else "complete",
        "diagnostic_outputs_are_scientific_results": False if diagnostic else None,
        "run_signature": signature,
        "configuration_path": str(config_path.relative_to(PROJECT_ROOT)),
        "configuration_sha256": sha256_file(config_path),
        "command": " ".join(sys.argv),
        "started_utc": started_utc,
        "elapsed_seconds": float(time.perf_counter() - started),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "xgboost": xgboost.__version__,
            "platform": platform.platform(),
        },
        "protected_sha256": protected_hashes,
        "implementation_sha256": implementation_hashes,
        "features": features,
        "removed_features": config["training"]["removed_features"],
        "feature_inputs": config["training"]["feature_inputs"],
        "seeds": seeds,
        "n_scenario_scoped_APs": int(len(inventory)),
        "n_training_runs": int(len(training_records)),
        "positioning_branch_reported": "HYBRID",
        "official_test_artifacts_accessed": False,
        "saved_AP_Twin_predictions_accessed": False,
        "relocation_performed": False,
        "candidate_generation_performed": False,
        "input_paths": [str(path) for path in prepared.input_paths]
        + [str(path) for path in PROTECTED_PATHS.values()],
        "output_rows": {name: int(len(frame)) for name, frame in tables.items()},
        "output_sha256": {
            name: sha256_file(output_dir / name) for name in tables
        },
    }
    save_json(output_dir / "run_manifest.json", manifest)
    log(f"Complete in {manifest['elapsed_seconds']:.1f} seconds: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(
            PROJECT_ROOT
            / "config"
            / "cp8a_relocation_compatible_model_validation.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "outputs" / "cp8a"),
    )
    parser.add_argument("--scenario", help="Diagnostic-only scenario filter")
    parser.add_argument("--ap", type=int, help="Diagnostic-only AP filter")
    parser.add_argument("--seed", type=int, help="Diagnostic-only seed filter")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse only signature-compatible completed CP8A shards",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
