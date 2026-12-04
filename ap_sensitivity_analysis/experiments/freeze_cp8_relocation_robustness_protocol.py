# ============================================================
# experiments/freeze_cp8_relocation_robustness_protocol.py
# ------------------------------------------------------------
# Purpose:
# - Freeze CP8 robustness precision, RNG, residual pools, and relocated values.
# - Verify the deterministic relocated values reproduce the frozen CP8 winner.
#
# Scientific protocol:
# - Read training/validation artifacts only and never sample a residual here.
# - Preserve selected APs, coordinates, models, seeds, links, and RP populations.
# - Finish the immutable input freeze before robustness outcomes are generated.
# ============================================================

"""Freeze all candidate-independent inputs for CP8 relocation robustness."""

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

from planning.relocation_robustness import (  # noqa: E402
    paired_query_residual_pool,
    reference_rss_residual_pool,
    required_bernoulli_repetitions,
)
from planning.relocation_validation_selection import (  # noqa: E402
    evaluate_on_frozen_population,
    relocate_observed_links,
)
from positioning.heldout_map_synthesis import (  # noqa: E402
    attach_model_features,
    load_best_booster,
)
from positioning.relocation_compatible_validation import (  # noqa: E402
    build_positioning_conditions,
    load_wall_geometries,
    observed_link_keys,
    predict_observed_heldout_links,
)
from positioning.unseen_ap_validation import (  # noqa: E402
    prepare_cp6_data,
    run_frozen_positioning_branches,
)


CONFIG_PATH = PROJECT_ROOT / "config" / "cp8_relocation_robustness.json"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cp8_relocation_robustness"
SELECTION_DIR = PROJECT_ROOT / "outputs" / "cp8_relocation_validation_selection"
CP8A_DIR = PROJECT_ROOT / "outputs" / "cp8a"
VECTOR_FLOORPLAN = (
    REFERENCE_REPO
    / "floorplan_images"
    / "corrected"
    / "vector_floorplans_with_internal_walls.json"
)


def log(message: str) -> None:
    print(f"[cp8_robustness_freeze] {message}", flush=True)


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


def protected_path(label: str) -> Path:
    if label == "reference_vector_floorplans.json":
        return VECTOR_FLOORPLAN
    return PROJECT_ROOT / label


def verify_no_forbidden_path(path: Path) -> None:
    resolved = Path(path).resolve()
    lowered = [part.lower() for part in resolved.parts]
    if "predictions" in lowered or "test" in resolved.name.lower():
        raise RuntimeError(f"CP8 robustness forbids this input: {resolved}")


def verify_protected_files(config: dict[str, Any]) -> dict[str, str]:
    observed: dict[str, str] = {}
    for label, expected in config["protected_sha256"].items():
        path = protected_path(label)
        if not path.is_file():
            raise FileNotFoundError(path)
        observed[label] = sha256_file(path)
        if observed[label] != str(expected).lower():
            raise RuntimeError(f"Protected CP8 robustness input changed: {label}")
    return observed


def verify_config(config: dict[str, Any], frozen_positioning: dict[str, Any]) -> None:
    precision = config["precision"]
    repetitions = required_bernoulli_repetitions(
        two_sided_normal_quantile=precision["two_sided_normal_quantile"],
        maximum_worst_case_half_width=precision[
            "maximum_worst_case_half_width"
        ],
    )
    if repetitions != 9604 or repetitions != int(
        precision["fixed_repetitions_per_scenario_and_seed"]
    ):
        raise RuntimeError("Approved CP8 robustness repetition count changed")
    label = config["random_number_generation"]["protocol_label"].encode("utf-8")
    digest = hashlib.sha256(label).digest()
    rng = config["random_number_generation"]
    if hashlib.sha256(label).hexdigest() != rng["protocol_label_sha256"]:
        raise RuntimeError("Frozen RNG protocol label hash changed")
    if int.from_bytes(digest[:16], "big") != int(
        rng["base_entropy_first_128_sha256_bits_big_endian"]
    ):
        raise RuntimeError("Frozen RNG base entropy changed")
    if rng["scenario_order"] != [
        item["scenario"] for item in config["frozen_relocations"]
    ]:
        raise RuntimeError("Frozen scenario/RNG order changed")
    if rng["model_seed_order"] != [11, 22, 33, 44, 55]:
        raise RuntimeError("Frozen model seed order changed")
    if frozen_positioning["rss"]["method"] != "knn" or int(
        frozen_positioning["rss"]["k"]
    ) != 21:
        raise RuntimeError("Frozen CP1 RSS method changed")
    if frozen_positioning["rtt"]["loss"] != "linear":
        raise RuntimeError("Frozen CP1 RTT method changed")
    if not np.isclose(
        float(frozen_positioning["hybrid"]["alpha_RSS"]),
        0.033663064739976226,
        rtol=0.0,
        atol=1e-15,
    ):
        raise RuntimeError("Frozen CP1 hybrid alpha changed")


def verify_frozen_decisions(config: dict[str, Any]) -> None:
    decisions = load_json(SELECTION_DIR / "frozen_validation_decisions.json")
    archived = {
        str(item["scenario"]): item
        for item in decisions["decisions"]
        if item["validation_decision"] == "validation_selected_virtual_relocation"
    }
    expected_scenarios = config["random_number_generation"]["scenario_order"]
    if sorted(archived) != sorted(expected_scenarios):
        raise RuntimeError("Frozen relocation decision scenarios changed")
    for item in config["frozen_relocations"]:
        saved = archived[item["scenario"]]
        exact = {
            "selected_AP_id": int(saved["selected_AP_id"]),
            "candidate_id": str(saved["selected_candidate_id"]),
            "candidate_x_grid": float(saved["selected_candidate_x_grid"]),
            "candidate_y_grid": float(saved["selected_candidate_y_grid"]),
            "candidate_x_m": float(saved["selected_candidate_x_m"]),
            "candidate_y_m": float(saved["selected_candidate_y_m"]),
        }
        for field, value in exact.items():
            if isinstance(value, float):
                matches = np.isclose(float(item[field]), value, rtol=0.0, atol=1e-12)
            else:
                matches = item[field] == value
            if not matches:
                raise RuntimeError(
                    f"Frozen relocation changed: {item['scenario']}/{field}"
                )


def link_domain_keys(
    frozen_domains: pd.DataFrame,
    scenario: str,
    domain: str,
) -> set[tuple[str, str, int]]:
    selected = frozen_domains.loc[
        (frozen_domains["scenario"].astype(str) == str(scenario))
        & (frozen_domains["link_domain"].astype(str) == str(domain))
    ]
    return observed_link_keys(selected)


def verify_model_files(model_inventory: pd.DataFrame) -> None:
    if len(model_inventory) != 50:
        raise RuntimeError("Frozen selected CP8A model inventory is incomplete")
    for row in model_inventory.itertuples(index=False):
        path = PROJECT_ROOT / str(row.best_model_path)
        verify_no_forbidden_path(path)
        if sha256_file(path) != str(row.model_sha256):
            raise RuntimeError(f"Frozen CP8A model changed: {path}")


def main() -> None:
    started = time.perf_counter()
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Robustness freeze directory already exists: {OUTPUT_DIR}")
    config = load_json(CONFIG_PATH)
    frozen = load_json(PROJECT_ROOT / "outputs" / "cp1" / "frozen_positioning_config.json")
    verify_config(config, frozen)
    protected_hashes = verify_protected_files(config)
    verify_frozen_decisions(config)

    log("Loading training/validation-only inputs and verifying protected models...")
    prepared = prepare_cp6_data(REFERENCE_REPO)
    for path in prepared.input_paths:
        verify_no_forbidden_path(path)
    model_inventory = pd.read_csv(SELECTION_DIR / "frozen_model_inventory.csv")
    verify_model_files(model_inventory)
    frozen_domains = pd.read_csv(SELECTION_DIR / "frozen_observed_link_domains.csv")
    frozen_population = pd.read_csv(SELECTION_DIR / "frozen_comparison_population.csv")
    selected_metrics = pd.read_csv(SELECTION_DIR / "candidate_metrics_per_seed.csv")
    query_residuals = pd.read_csv(CP8A_DIR / "heldout_validation_residuals.csv")
    original_predictions = pd.read_csv(CP8A_DIR / "synthesized_observed_links.csv")
    walls = load_wall_geometries(VECTOR_FLOORPLAN)
    features = load_json(
        PROJECT_ROOT / "config" / "cp8a_relocation_compatible_model_validation.json"
    )["training"]["features"]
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

    reference_pool_frames: list[pd.DataFrame] = []
    query_pool_frames: list[pd.DataFrame] = []
    prediction_frames: list[pd.DataFrame] = []
    audit_rows: list[dict[str, Any]] = []
    booster_cache: dict[tuple[str, int, int, str], Any] = {}
    seeds = config["random_number_generation"]["model_seed_order"]

    for relocation in config["frozen_relocations"]:
        scenario = str(relocation["scenario"])
        ap_id = int(relocation["selected_AP_id"])
        log(f"Freezing {scenario}/AP{ap_id} residual and relocated-value inputs...")
        scenario_rps = prepared.val_rps.loc[
            prepared.val_rps["scenario"].astype(str) == scenario
        ].reset_index(drop=True)
        reference_all = rss_reference_features.loc[
            rss_reference_features["scenario"].astype(str) == scenario
        ].reset_index(drop=True)
        rss_query_all = rss_query_features.loc[
            rss_query_features["scenario"].astype(str) == scenario
        ].reset_index(drop=True)
        rtt_query_all = prepared.rtt_val.loc[
            prepared.rtt_val["scenario"].astype(str) == scenario
        ].reset_index(drop=True)
        reference_heldout = reference_all.loc[
            reference_all["AP_id_raw"].astype(int) == ap_id
        ].reset_index(drop=True)
        rss_query_heldout = rss_query_all.loc[
            rss_query_all["AP_id_raw"].astype(int) == ap_id
        ].reset_index(drop=True)
        rtt_query_heldout = rtt_query_all.loc[
            rtt_query_all["AP_id_raw"].astype(int) == ap_id
        ].reset_index(drop=True)
        relocated_reference = relocate_observed_links(
            reference_heldout,
            candidate_x_grid=float(relocation["candidate_x_grid"]),
            candidate_y_grid=float(relocation["candidate_y_grid"]),
            walls_by_scenario=walls,
        )
        relocated_rss_query = relocate_observed_links(
            rss_query_heldout,
            candidate_x_grid=float(relocation["candidate_x_grid"]),
            candidate_y_grid=float(relocation["candidate_y_grid"]),
            walls_by_scenario=walls,
        )
        relocated_rtt_query = relocate_observed_links(
            rtt_query_heldout,
            candidate_x_grid=float(relocation["candidate_x_grid"]),
            candidate_y_grid=float(relocation["candidate_y_grid"]),
            walls_by_scenario=walls,
        )
        frozen_rp_keys = set(
            frozen_population.loc[
                (frozen_population["scenario"].astype(str) == scenario)
                & frozen_population["included_in_frozen_population"].astype(bool),
                "rp_key",
            ].astype(str)
        )
        if not frozen_rp_keys:
            raise RuntimeError(f"Frozen comparison population is empty: {scenario}")

        for seed in seeds:
            query_pool = paired_query_residual_pool(
                query_residuals,
                scenario=scenario,
                ap_id=ap_id,
                seed=int(seed),
            )
            reference_pool = reference_rss_residual_pool(
                original_predictions,
                prepared.rss_train,
                scenario=scenario,
                ap_id=ap_id,
                seed=int(seed),
            )
            query_pool_frames.append(query_pool)
            reference_pool_frames.append(reference_pool)

            records = model_inventory.loc[
                (model_inventory["scenario"].astype(str) == scenario)
                & (model_inventory["heldout_AP_id"].astype(int) == ap_id)
                & (model_inventory["seed"].astype(int) == int(seed))
            ]
            boosters: dict[str, Any] = {}
            for modality in ["RSS", "RTT"]:
                record = records.loc[records["modality"].astype(str) == modality]
                if len(record) != 1:
                    raise RuntimeError("Frozen model inventory identity is incomplete")
                row = record.iloc[0]
                key = (scenario, ap_id, int(seed), modality)
                if key not in booster_cache:
                    booster_cache[key] = load_best_booster(
                        PROJECT_ROOT / str(row["best_model_path"]),
                        expected_rounds=int(row["best_iteration"]) + 1,
                    )
                boosters[modality] = booster_cache[key]

            ref_structural, twin_reference = predict_observed_heldout_links(
                boosters["RSS"],
                relocated_reference,
                features,
                modality="RSS",
                split="train_reference",
                seed=int(seed),
            )
            rss_structural, twin_rss = predict_observed_heldout_links(
                boosters["RSS"],
                relocated_rss_query,
                features,
                modality="RSS",
                split="validation_query",
                seed=int(seed),
            )
            rtt_structural, twin_rtt = predict_observed_heldout_links(
                boosters["RTT"],
                relocated_rtt_query,
                features,
                modality="RTT",
                split="validation_query",
                seed=int(seed),
            )
            domains_match = (
                observed_link_keys(ref_structural)
                == link_domain_keys(frozen_domains, scenario, "reference_RSS")
                and observed_link_keys(rss_structural)
                == link_domain_keys(frozen_domains, scenario, "validation_query_RSS")
                and observed_link_keys(rtt_structural)
                == link_domain_keys(frozen_domains, scenario, "validation_query_RTT")
            )
            if not domains_match:
                raise RuntimeError("Frozen relocated structural link domain changed")
            for structural in [ref_structural, rss_structural, rtt_structural]:
                saved = structural.copy()
                saved.insert(0, "candidate_id", str(relocation["candidate_id"]))
                saved.insert(0, "selected_AP_id", ap_id)
                prediction_frames.append(saved)

            conditions, source_audit = build_positioning_conditions(
                reference_all,
                rss_query_all,
                rtt_query_all,
                twin_reference,
                twin_rss,
                twin_rtt,
                ap_id=ap_id,
            )
            reference_c, rss_c, rtt_c = conditions["C_twin"]
            hybrid = run_frozen_positioning_branches(
                reference_c,
                rss_c,
                rtt_c,
                scenario_rps,
                frozen,
            )["HYBRID"]
            metrics, _, failures = evaluate_on_frozen_population(
                hybrid,
                frozen_rp_keys,
            )
            archived = selected_metrics.loc[
                (selected_metrics["scenario"].astype(str) == scenario)
                & (
                    selected_metrics["candidate_id"].astype(str)
                    == str(relocation["candidate_id"])
                )
                & (selected_metrics["seed"].astype(int) == int(seed))
            ]
            if len(archived) != 1:
                raise RuntimeError("Frozen selected-candidate metric is missing")
            difference = abs(float(metrics["RMSE_m"]) - float(archived["RMSE_m"].iloc[0]))
            if metrics["status"] != "defined" or difference > 1e-12 or len(failures):
                raise RuntimeError(
                    f"Relocated prediction reconstruction differs: {scenario}/seed{seed}"
                )
            audit_rows.append(
                {
                    "scenario": scenario,
                    "selected_AP_id": ap_id,
                    "candidate_id": str(relocation["candidate_id"]),
                    "seed": int(seed),
                    "n_reference_RSS_residuals": int(len(reference_pool)),
                    "n_paired_query_residuals": int(len(query_pool)),
                    "n_frozen_population_RPs": int(len(frozen_rp_keys)),
                    "unperturbed_reconstructed_RMSE_m": float(metrics["RMSE_m"]),
                    "archived_selected_candidate_RMSE_m": float(
                        archived["RMSE_m"].iloc[0]
                    ),
                    "absolute_RMSE_difference_m": difference,
                    "structural_link_domains_match": domains_match,
                    "condition_C_measured_heldout_values": int(
                        source_audit["n_C_measured_heldout_values"]
                    ),
                }
            )

    OUTPUT_DIR.mkdir(parents=True)
    tables = {
        "frozen_reference_rss_residual_pool.csv": pd.concat(
            reference_pool_frames, ignore_index=True
        ),
        "frozen_query_paired_residual_pool.csv": pd.concat(
            query_pool_frames, ignore_index=True
        ),
        "frozen_relocated_predictions.csv": pd.concat(
            prediction_frames, ignore_index=True
        ),
        "unperturbed_reconstruction_audit.csv": pd.DataFrame(audit_rows),
    }
    for filename, frame in tables.items():
        frame.to_csv(OUTPUT_DIR / filename, index=False)
    frozen_files = {
        filename: sha256_file(OUTPUT_DIR / filename) for filename in tables
    }
    manifest = {
        "checkpoint": "8_robustness",
        "stage": "pre_outcome_input_freeze",
        "status": "frozen_ready_for_fixed_robustness_execution",
        "config_sha256": sha256_file(CONFIG_PATH),
        "protected_sha256": protected_hashes,
        "frozen_files_sha256": frozen_files,
        "fixed_repetitions_per_scenario_and_seed": 9604,
        "n_scenario_seed_cells": 25,
        "n_total_fixed_repetitions": 240100,
        "random_number_configuration": config["random_number_generation"],
        "residual_sign": "measured_minus_predicted",
        "robustness_outcomes_computed": False,
        "random_draws_performed": False,
        "official_test_artifacts_accessed": False,
        "models_trained_or_tuned": 0,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    save_json(OUTPUT_DIR / "input_freeze_manifest.json", manifest)
    log(f"Input freeze complete in {manifest['elapsed_seconds']:.1f} seconds")


if __name__ == "__main__":
    main()
