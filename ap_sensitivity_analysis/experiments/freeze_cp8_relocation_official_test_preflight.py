# ============================================================
# experiments/freeze_cp8_relocation_official_test_preflight.py
# ------------------------------------------------------------
# Purpose:
# - Verify the complete frozen CP8 identity before any official-test access.
# - Create an auditable authorization manifest for the one-time test run.
#
# Scientific protocol:
# - Read only frozen train/validation-side artifacts and implementations.
# - Stop on any identity mismatch; do not open an official-test artifact here.
# ============================================================

"""Freeze the complete CP8 identity before the one-time official-test access."""

from __future__ import annotations

import ast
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

from positioning.relocation_compatible_validation import (  # noqa: E402
    FEATURES_RELOCATION_COMPATIBLE,
)
from positioning.unseen_ap_validation import prepare_cp6_data  # noqa: E402


CONFIG_PATH = PROJECT_ROOT / "config" / "cp8_relocation_official_test.json"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cp8_relocation_official_test"
SELECTION_DIR = PROJECT_ROOT / "outputs" / "cp8_relocation_validation_selection"
VECTOR_FLOORPLAN = (
    REFERENCE_REPO
    / "floorplan_images"
    / "corrected"
    / "vector_floorplans_with_internal_walls.json"
)


def log(message: str) -> None:
    print(f"[cp8_official_preflight] {message}", flush=True)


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


def reject_test_path(path: Path) -> None:
    resolved = Path(path).resolve()
    if "test" in resolved.name.lower() or "predictions" in [
        part.lower() for part in resolved.parts
    ]:
        raise RuntimeError(f"Pre-test freeze attempted forbidden access: {resolved}")


def verify_protected_files(config: dict[str, Any]) -> dict[str, str]:
    observed: dict[str, str] = {}
    for label, expected in config["protected_sha256"].items():
        path = protected_path(label)
        if not path.is_file():
            raise FileNotFoundError(path)
        reject_test_path(path)
        observed[label] = sha256_file(path)
        if observed[label] != str(expected).lower():
            raise RuntimeError(f"Frozen CP8 artifact changed: {label}")
    return observed


def verify_config_and_decisions(config: dict[str, Any]) -> None:
    if config["models"]["features"] != FEATURES_RELOCATION_COMPATIBLE:
        raise RuntimeError("Relocation-compatible feature schema changed")
    if config["models"]["seeds"] != [11, 22, 33, 44, 55]:
        raise RuntimeError("Frozen model seed set changed")
    if config["positioning"]["branch"] != "HYBRID":
        raise RuntimeError("Frozen positioning branch changed")
    if config["test_link_domain"]["visibility_inference"] is not False:
        raise RuntimeError("Frozen link-visibility rule changed")
    if [item["scenario"] for item in config["frozen_relocations"]] != [
        "apartment",
        "building",
        "corridor",
        "lecture_theatre",
        "office2",
    ]:
        raise RuntimeError("Frozen relocation scenario inventory changed")

    decision_payload = load_json(
        SELECTION_DIR / "frozen_validation_decisions.json"
    )
    selected = {
        str(item["scenario"]): item
        for item in decision_payload["decisions"]
        if item["validation_decision"] == "validation_selected_virtual_relocation"
    }
    if set(selected) != {
        item["scenario"] for item in config["frozen_relocations"]
    }:
        raise RuntimeError("Frozen decision scenario set changed")
    office = [
        item for item in decision_payload["decisions"] if item["scenario"] == "office"
    ]
    if len(office) != 1 or office[0]["validation_decision"] != (
        "no_validation_selected_relocation"
    ):
        raise RuntimeError("Office must remain excluded because no relocation was frozen")
    for expected in config["frozen_relocations"]:
        actual = selected[expected["scenario"]]
        exact = {
            "selected_AP_id": int(actual["selected_AP_id"]),
            "candidate_id": str(actual["selected_candidate_id"]),
            "relocated_x_grid": float(actual["selected_candidate_x_grid"]),
            "relocated_y_grid": float(actual["selected_candidate_y_grid"]),
            "relocated_x_m": float(actual["selected_candidate_x_m"]),
            "relocated_y_m": float(actual["selected_candidate_y_m"]),
        }
        for field, value in exact.items():
            if isinstance(value, float):
                matches = np.isclose(
                    float(expected[field]), value, rtol=0.0, atol=1e-12
                )
            else:
                matches = expected[field] == value
            if not matches:
                raise RuntimeError(
                    f"Frozen relocation identity changed: {expected['scenario']}/{field}"
                )


def verify_positioning_and_robustness(config: dict[str, Any]) -> None:
    positioning = load_json(PROJECT_ROOT / "outputs" / "cp1" / "frozen_positioning_config.json")
    if positioning["rss"]["method"] != "knn" or int(positioning["rss"]["k"]) != 21:
        raise RuntimeError("Frozen RSS method changed")
    if positioning["rtt"]["method"] != "nonlinear_least_squares" or (
        positioning["rtt"]["loss"] != "linear"
    ):
        raise RuntimeError("Frozen RTT method changed")
    if not np.isclose(
        float(positioning["hybrid"]["alpha_RSS"]),
        float(config["positioning"]["alpha_RSS"]),
        rtol=0.0,
        atol=1e-15,
    ):
        raise RuntimeError("Frozen hybrid alpha changed")
    robustness = load_json(
        PROJECT_ROOT / "outputs" / "cp8_relocation_robustness" / "run_manifest.json"
    )
    if robustness.get("status") != "complete":
        raise RuntimeError("Approved robustness procedure is incomplete")
    exact = {
        "fixed_repetitions_per_scenario_and_seed": 9604,
        "n_scenario_seed_cells": 25,
        "n_total_fixed_repetitions": 240100,
        "adaptive_extension_or_stopping_performed": False,
        "AP_or_candidate_reselection_performed": False,
        "models_trained_tuned_or_selected": 0,
        "official_test_artifacts_accessed": False,
    }
    for field, value in exact.items():
        if robustness.get(field) != value:
            raise RuntimeError(f"Frozen robustness identity changed: {field}")


def verify_models(config: dict[str, Any]) -> dict[str, str]:
    inventory = pd.read_csv(SELECTION_DIR / "frozen_model_inventory.csv")
    selected_pairs = {
        (item["scenario"], int(item["selected_AP_id"]))
        for item in config["frozen_relocations"]
    }
    observed_pairs = set(
        zip(
            inventory["scenario"].astype(str),
            inventory["heldout_AP_id"].astype(int),
            strict=True,
        )
    )
    if observed_pairs != selected_pairs or len(inventory) != 50:
        raise RuntimeError("Frozen CP8A model inventory changed")
    if set(inventory["seed"].astype(int)) != {11, 22, 33, 44, 55}:
        raise RuntimeError("Frozen CP8A model seeds changed")
    if set(inventory["modality"].astype(str)) != {"RSS", "RTT"}:
        raise RuntimeError("Frozen CP8A model modalities changed")
    for encoded in inventory["features"]:
        if ast.literal_eval(str(encoded)) != FEATURES_RELOCATION_COMPATIBLE:
            raise RuntimeError("Frozen model feature order changed")
    for field, expected in {
        "representation": "relocation_compatible_wall_context_geometry",
        "source_population": "original_joint_valid_wall_context_rows",
        "fitting_level": "AP_RP_geometry_after_runtime_aggregation",
        "sample_weighting": "none",
        "status": "complete",
    }.items():
        if not (inventory[field].astype(str) == expected).all():
            raise RuntimeError(f"Frozen model provenance changed: {field}")
    hashes: dict[str, str] = {}
    for row in inventory.itertuples(index=False):
        model_path = PROJECT_ROOT / str(row.best_model_path)
        reject_test_path(model_path)
        observed = sha256_file(model_path)
        if observed != str(row.model_sha256):
            raise RuntimeError(f"Frozen CP8A model changed: {model_path}")
        hashes[str(Path(row.best_model_path).as_posix())] = observed
    return hashes


def verify_training_reference(config: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    prepared = prepare_cp6_data(REFERENCE_REPO)
    for path in prepared.input_paths:
        reject_test_path(path)
    saved = pd.read_csv(PROJECT_ROOT / config["RSS_reference_map"]["measured_source"])
    columns = [
        "scenario",
        "rp_key",
        "AP_id_raw",
        "RX_x",
        "RX_y",
        "AP_x",
        "AP_y",
        "RP_x_m",
        "RP_y_m",
        "AP_x_m",
        "AP_y_m",
        "RSS_dBm",
    ]
    left = saved[columns].sort_values(["scenario", "rp_key", "AP_id_raw"]).reset_index(drop=True)
    right = prepared.rss_train[columns].sort_values(
        ["scenario", "rp_key", "AP_id_raw"]
    ).reset_index(drop=True)
    if len(left) != len(right):
        raise RuntimeError("Frozen RSS reference-map row count changed")
    identities = ["scenario", "rp_key", "AP_id_raw"]
    if not left[identities].equals(right[identities]):
        raise RuntimeError("Frozen RSS reference-map identities changed")
    numeric = [column for column in columns if column not in identities]
    if not np.allclose(
        left[numeric].to_numpy(dtype=float),
        right[numeric].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-12,
    ):
        raise RuntimeError("Frozen RSS reference-map values changed")

    for relocation in config["frozen_relocations"]:
        scenario = relocation["scenario"]
        ap_id = int(relocation["selected_AP_id"])
        coordinates = prepared.rss_train.loc[
            (prepared.rss_train["scenario"].astype(str) == scenario)
            & (prepared.rss_train["AP_id_raw"].astype(int) == ap_id),
            ["AP_x", "AP_y"],
        ].drop_duplicates()
        expected = np.asarray(
            [relocation["original_x_grid"], relocation["original_y_grid"]],
            dtype=float,
        )
        if len(coordinates) != 1 or not np.allclose(
            coordinates.iloc[0].to_numpy(dtype=float),
            expected,
            rtol=0.0,
            atol=1e-12,
        ):
            raise RuntimeError(f"Original selected-AP coordinate changed: {scenario}")
    audit = {
        "n_RSS_reference_links": int(len(left)),
        "n_RSS_reference_RPs": int(left["rp_key"].nunique()),
        "maximum_absolute_numeric_difference": float(
            np.abs(
                left[numeric].to_numpy(dtype=float)
                - right[numeric].to_numpy(dtype=float)
            ).max()
        ),
    }
    return [str(path) for path in prepared.input_paths], audit


def main() -> None:
    started = time.perf_counter()
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Official-test output directory already exists: {OUTPUT_DIR}")
    config = load_json(CONFIG_PATH)
    log("Verifying protected hashes without opening official-test artifacts...")
    protected_hashes = verify_protected_files(config)
    verify_config_and_decisions(config)
    verify_positioning_and_robustness(config)
    model_hashes = verify_models(config)
    training_inputs, reference_audit = verify_training_reference(config)
    OUTPUT_DIR.mkdir(parents=True)
    manifest = {
        "checkpoint": "8_official_test",
        "stage": "complete_freeze_before_official_test_access",
        "status": "frozen_authorized_for_one_time_official_test_access",
        "config_sha256": sha256_file(CONFIG_PATH),
        "protected_sha256": protected_hashes,
        "frozen_model_sha256": model_hashes,
        "training_validation_input_paths": training_inputs,
        "RSS_reference_map_audit": reference_audit,
        "frozen_relocations": config["frozen_relocations"],
        "frozen_model_seeds": config["models"]["seeds"],
        "frozen_features": config["models"]["features"],
        "frozen_positioning": config["positioning"],
        "frozen_test_link_domain_rule": config["test_link_domain"],
        "frozen_test_comparison_population_rule": config["comparison_population"],
        "official_test_artifacts_accessed": False,
        "saved_legacy_test_predictions_accessed": False,
        "positioning_error_outcomes_computed_or_inspected": False,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    save_json(OUTPUT_DIR / "pretest_freeze_manifest.json", manifest)
    log("Complete freeze verified; one-time official-test access is now authorized")


if __name__ == "__main__":
    main()
