"""Recompute CP8A positioning after the stable-link-order coding correction.

This script reuses completed CP8A boosters and residuals. It never calls model
fitting and never reads official-test or saved prediction artifacts.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_REPO = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.run_cp8a_relocation_compatible_validation import (  # noqa: E402
    PROTECTED_PATHS,
    load_json,
    position_or_load,
    save_json,
    sha256_file,
    verify_config,
    verify_no_forbidden_path,
    verify_protected_files,
)
from positioning.heldout_map_synthesis import (  # noqa: E402
    aggregate_contributions,
    aggregate_rankings,
    attach_model_features,
    compute_fixed_contributions_and_ranking,
    fixed_population_membership,
)
from positioning.relocation_compatible_validation import (  # noqa: E402
    FEATURES_RELOCATION_COMPATIBLE,
    REMOVED_RAW_LOS_FEATURES,
)
from positioning.unseen_ap_validation import (  # noqa: E402
    aggregate_positioning_contribution,
    prepare_cp6_data,
    scenario_ap_inventory,
)


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cp8a"
CONFIG_PATH = (
    PROJECT_ROOT / "config" / "cp8a_relocation_compatible_model_validation.json"
)


def log(message: str) -> None:
    print(f"[cp8a_stable_order_postprocess] {message}", flush=True)


def file_set_hash(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: str(item)):
        digest.update(str(path.relative_to(OUTPUT_DIR)).encode("utf-8"))
        digest.update(sha256_file(path).encode("ascii"))
    return digest.hexdigest()


def validate_training_record(
    record: dict[str, Any],
    *,
    scenario: str,
    ap_id: int,
    seed: int,
    modality: str,
    original_signature: str,
) -> None:
    expected = {
        "run_signature": original_signature,
        "scenario": scenario,
        "heldout_AP_id": int(ap_id),
        "seed": int(seed),
        "modality": modality,
        "representation": "relocation_compatible_wall_context_geometry",
        "source_population": "original_joint_valid_wall_context_rows",
        "fitting_level": "AP_RP_geometry_after_runtime_aggregation",
        "sample_weighting": "none",
        "status": "complete",
    }
    for field, value in expected.items():
        if record.get(field) != value:
            raise RuntimeError(
                f"Archived training provenance mismatch in {field}: "
                f"{scenario}/AP{ap_id}/seed{seed}/{modality}"
            )
    if record.get("features") != FEATURES_RELOCATION_COMPATIBLE:
        raise RuntimeError("Archived relocation-compatible features changed")
    if record.get("removed_features") != REMOVED_RAW_LOS_FEATURES:
        raise RuntimeError("Archived removed-feature list changed")
    if int(record["n_removed_fit_geometry"]) <= 0:
        raise RuntimeError("Held-out AP was not removed from fitting")
    if int(record["n_removed_early_geometry"]) <= 0:
        raise RuntimeError("Held-out AP was not removed from early stopping")
    model_path = PROJECT_ROOT / str(record["best_model_path"])
    residual_path = PROJECT_ROOT / str(record["residual_path"])
    if not model_path.is_file() or not residual_path.is_file():
        raise FileNotFoundError(model_path if not model_path.is_file() else residual_path)


def consolidate_positioning(
    contributions: list[pd.DataFrame],
    estimates: list[pd.DataFrame],
    structural: list[pd.DataFrame],
    audits: list[pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    contribution = pd.concat(contributions, ignore_index=True).sort_values(
        ["scenario", "heldout_AP_id", "seed", "branch"]
    )
    estimate = pd.concat(estimates, ignore_index=True).sort_values(
        ["scenario", "heldout_AP_id", "seed", "condition", "rp_key"]
    )
    memberships: list[pd.DataFrame] = []
    fixed_frames: list[pd.DataFrame] = []
    ranking_rows: list[dict[str, Any]] = []
    for _, group in estimate.groupby(["scenario", "seed", "branch"], sort=True):
        membership = fixed_population_membership(group)
        fixed, ranking = compute_fixed_contributions_and_ranking(group, membership)
        memberships.append(membership)
        fixed_frames.append(fixed)
        ranking_rows.append(ranking)
    fixed = pd.concat(fixed_frames, ignore_index=True).sort_values(
        ["scenario", "heldout_AP_id", "seed", "branch"]
    )
    rankings = pd.DataFrame(ranking_rows).sort_values(
        ["scenario", "seed", "branch"]
    )
    return {
        "synthesized_observed_links.csv": pd.concat(
            structural,
            ignore_index=True,
        ).sort_values(
            ["scenario", "heldout_AP_id", "seed", "split", "modality", "rp_key"]
        ),
        "condition_source_and_domain_audit.csv": pd.concat(
            audits,
            ignore_index=True,
        ).sort_values(["scenario", "heldout_AP_id", "seed"]),
        "hybrid_positioning_contribution_per_seed.csv": contribution,
        "hybrid_positioning_contribution_multiseed.csv": (
            aggregate_positioning_contribution(contribution)
        ),
        "hybrid_positioning_estimates_per_seed.csv": estimate,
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


def main() -> None:
    started = time.perf_counter()
    if not OUTPUT_DIR.is_dir():
        raise FileNotFoundError(OUTPUT_DIR)
    config = load_json(CONFIG_PATH)
    protected_hashes = verify_protected_files(config)
    frozen = load_json(PROTECTED_PATHS["outputs/cp1/frozen_positioning_config.json"])
    verify_config(config, frozen)
    original_manifest_path = OUTPUT_DIR / "run_manifest.json"
    original_manifest = load_json(original_manifest_path)
    if original_manifest.get("status") != "complete":
        raise RuntimeError("CP8A full-run manifest is not complete")
    if original_manifest.get("configuration_sha256") != sha256_file(CONFIG_PATH):
        raise RuntimeError("CP8A configuration changed since model training")
    if original_manifest.get("protected_sha256") != protected_hashes:
        raise RuntimeError("CP8A protected provenance changed since model training")
    if original_manifest.get("n_training_runs") != 340:
        raise RuntimeError("CP8A model inventory is incomplete")
    if original_manifest.get("official_test_artifacts_accessed") is not False:
        raise RuntimeError("Original CP8A run does not attest official-test exclusion")

    model_paths = list((OUTPUT_DIR / "models").glob("*.ubj"))
    training_paths = list((OUTPUT_DIR / "run_shards").glob("*_training.json"))
    residual_paths = list((OUTPUT_DIR / "run_shards").glob("*_residuals.csv"))
    if not (len(model_paths) == len(training_paths) == len(residual_paths) == 340):
        raise RuntimeError("Expected 340 saved models, training records, and residuals")
    immutable_before = {
        "models_file_set_sha256": file_set_hash(model_paths),
        "training_records_file_set_sha256": file_set_hash(training_paths),
        "residual_shards_file_set_sha256": file_set_hash(residual_paths),
    }
    old_fixed = pd.read_csv(
        OUTPUT_DIR / "fixed_population_contributions_and_ranks_per_seed.csv"
    )
    old_b_spread = (
        old_fixed.groupby(["scenario", "seed"])["RMSE_B_measured_m"]
        .agg(lambda values: float(values.max() - values.min()))
        .groupby("scenario")
        .max()
        .to_dict()
    )

    prepared = prepare_cp6_data(REFERENCE_REPO)
    for path in prepared.input_paths:
        verify_no_forbidden_path(path)
    inventory = scenario_ap_inventory(prepared)
    seeds = list(config["training"]["seeds"])
    features = config["training"]["features"]
    rss_reference = attach_model_features(
        prepared.rss_train,
        prepared.xgb_train_joint_geometry,
        features,
    )
    rss_query = attach_model_features(
        prepared.rss_val,
        prepared.xgb_val_joint_geometry,
        features,
    )
    script_hash = sha256_file(Path(__file__))
    helper_hash = sha256_file(
        PROJECT_ROOT / "positioning" / "relocation_compatible_validation.py"
    )
    postprocess_signature = hashlib.sha256(
        (
            str(original_manifest["run_signature"])
            + script_hash
            + helper_hash
        ).encode("ascii")
    ).hexdigest()

    contribution_frames: list[pd.DataFrame] = []
    estimate_frames: list[pd.DataFrame] = []
    structural_frames: list[pd.DataFrame] = []
    audit_frames: list[pd.DataFrame] = []
    completed = 0
    total = len(inventory) * len(seeds)
    for ap in inventory.itertuples(index=False):
        scenario = str(ap.scenario)
        ap_id = int(ap.AP_id_raw)
        for seed in seeds:
            completed += 1
            if completed == 1 or completed % 20 == 0 or completed == total:
                log(f"[{completed}/{total}] {scenario}/AP{ap_id}, seed={seed}")
            records: dict[str, dict[str, Any]] = {}
            residuals: dict[str, pd.DataFrame] = {}
            for modality in ["RSS", "RTT"]:
                stem = f"{scenario}_AP{ap_id}_seed{seed}_{modality.lower()}"
                record_path = OUTPUT_DIR / "run_shards" / f"{stem}_training.json"
                record = load_json(record_path)
                validate_training_record(
                    record,
                    scenario=scenario,
                    ap_id=ap_id,
                    seed=seed,
                    modality=modality,
                    original_signature=str(original_manifest["run_signature"]),
                )
                records[modality] = record
                residuals[modality] = pd.read_csv(
                    PROJECT_ROOT / str(record["residual_path"])
                )
            metrics, estimates, structural, audit = position_or_load(
                prepared=prepared,
                config=config,
                frozen=frozen,
                output_dir=OUTPUT_DIR,
                signature=postprocess_signature,
                scenario=scenario,
                ap_id=ap_id,
                seed=seed,
                records=records,
                residuals=residuals,
                rss_reference_features=rss_reference,
                rss_query_features=rss_query,
                resume=False,
            )
            contribution_frames.append(metrics)
            estimate_frames.append(estimates)
            structural_frames.append(structural)
            audit_frames.append(audit)
    tables = consolidate_positioning(
        contribution_frames,
        estimate_frames,
        structural_frames,
        audit_frames,
    )
    for filename, frame in tables.items():
        frame.to_csv(OUTPUT_DIR / filename, index=False)

    new_fixed = tables["fixed_population_contributions_and_ranks_per_seed.csv"]
    new_b_spread = (
        new_fixed.groupby(["scenario", "seed"])["RMSE_B_measured_m"]
        .agg(lambda values: float(values.max() - values.min()))
        .groupby("scenario")
        .max()
        .to_dict()
    )
    if any(value != 0.0 for value in new_b_spread.values()):
        raise RuntimeError(f"Stable B-condition ordering failed: {new_b_spread}")
    immutable_after = {
        "models_file_set_sha256": file_set_hash(model_paths),
        "training_records_file_set_sha256": file_set_hash(training_paths),
        "residual_shards_file_set_sha256": file_set_hash(residual_paths),
    }
    if immutable_before != immutable_after:
        raise RuntimeError("Post-processing changed a model or training/residual shard")

    provenance_copy = OUTPUT_DIR / "run_manifest_pre_positioning_order_bugfix.json"
    if provenance_copy.exists():
        raise FileExistsError(provenance_copy)
    save_json(provenance_copy, original_manifest)
    correction = {
        "correction": "stable_link_order_for_set_valued_positioning_inputs",
        "reason": (
            "Scientifically identical B inputs had AP-dependent row order, causing "
            "solver-roundoff differences and a spurious tie ranking."
        ),
        "models_retrained": False,
        "official_test_artifacts_accessed": False,
        "saved_prediction_artifacts_accessed": False,
        "old_max_B_RMSE_spread_by_scenario_m": old_b_spread,
        "new_max_B_RMSE_spread_by_scenario_m": new_b_spread,
        "immutable_training_artifacts_before": immutable_before,
        "immutable_training_artifacts_after": immutable_after,
        "postprocess_signature": postprocess_signature,
        "postprocess_script_sha256": script_hash,
        "relocation_helper_sha256": helper_hash,
        "elapsed_seconds": float(time.perf_counter() - started),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    save_json(OUTPUT_DIR / "positioning_order_bugfix_audit.json", correction)

    revised_manifest = dict(original_manifest)
    revised_manifest["positioning_order_bugfix"] = correction
    revised_manifest["run_manifest_before_bugfix"] = str(
        provenance_copy.relative_to(PROJECT_ROOT)
    )
    revised_manifest["implementation_sha256"] = {
        **dict(original_manifest["implementation_sha256"]),
        "positioning/relocation_compatible_validation.py": helper_hash,
        "experiments/postprocess_cp8a_stable_positioning_order.py": script_hash,
    }
    output_names = list(original_manifest["output_sha256"])
    revised_manifest["output_sha256"] = {
        name: sha256_file(OUTPUT_DIR / name) for name in output_names
    }
    revised_manifest["positioning_outputs_recomputed_without_retraining"] = True
    revised_manifest["official_test_artifacts_accessed"] = False
    revised_manifest["saved_AP_Twin_predictions_accessed"] = False
    save_json(original_manifest_path, revised_manifest)
    log(
        f"Complete in {correction['elapsed_seconds']:.1f} seconds; "
        "models and training residuals unchanged"
    )


if __name__ == "__main__":
    main()
