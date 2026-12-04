# ============================================================
# experiments/freeze_cp8_relocation_validation_protocol.py
# ------------------------------------------------------------
# Purpose:
# - Freeze CP8 AP selections and the complete train/validation RP-support
#   candidate inventory before any candidate performance is computed.
# - Build measured-status-quo and CP8A twin-origin controls, then freeze the
#   candidate-independent validation RP comparison populations.
#
# Scientific protocol:
# - Read training/validation and frozen CP7/CP8/CP8A evidence only.
# - Do not score a relocation candidate in this script.
# - Preserve Office's measured AP-selection tie as unavailable.
# ============================================================

"""Freeze the CP8 validation-selection protocol, controls, and RP populations."""

from __future__ import annotations

import ast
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_REPO = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from planning.relocation_validation_selection import (  # noqa: E402
    build_frozen_candidate_inventory,
    evaluate_on_frozen_population,
    relocate_observed_links,
    verify_no_candidate_existing_ap_overlap,
)
from positioning.heldout_map_synthesis import (  # noqa: E402
    attach_model_features,
    load_best_booster,
)
from positioning.relocation_compatible_validation import (  # noqa: E402
    FEATURES_RELOCATION_COMPATIBLE,
    build_positioning_conditions,
    load_wall_geometries,
    observed_link_keys,
    predict_observed_heldout_links,
)
from positioning.unseen_ap_validation import (  # noqa: E402
    prepare_cp6_data,
    run_frozen_positioning_branches,
)


# ============================================================
# Section 1 - Paths, configuration, and hashes
# ============================================================

CONFIG_PATH = PROJECT_ROOT / "config" / "cp8_relocation_validation_selection.json"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cp8_relocation_validation_selection"
PROTECTED_PATHS = {
    "checkpoint_reports/CP_8_single_ap_relocation.md": PROJECT_ROOT
    / "checkpoint_reports"
    / "CP_8_single_ap_relocation.md",
    "checkpoint_reports/CP_8A_relocation_compatible_model_validation.md": (
        PROJECT_ROOT
        / "checkpoint_reports"
        / "CP_8A_relocation_compatible_model_validation.md"
    ),
    "outputs/cp7/fixed_population_contribution_multiseed.csv": PROJECT_ROOT
    / "outputs"
    / "cp7"
    / "fixed_population_contribution_multiseed.csv",
    "outputs/cp8a/run_manifest.json": PROJECT_ROOT
    / "outputs"
    / "cp8a"
    / "run_manifest.json",
    "outputs/cp8a/training_runs.csv": PROJECT_ROOT
    / "outputs"
    / "cp8a"
    / "training_runs.csv",
    "outputs/cp8a/positioning_order_bugfix_audit.json": PROJECT_ROOT
    / "outputs"
    / "cp8a"
    / "positioning_order_bugfix_audit.json",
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
    "positioning/relocation_compatible_validation.py": PROJECT_ROOT
    / "positioning"
    / "relocation_compatible_validation.py",
    "reference_vector_floorplans.json": REFERENCE_REPO
    / "floorplan_images"
    / "corrected"
    / "vector_floorplans_with_internal_walls.json",
}


def log(message: str) -> None:
    print(f"[cp8_protocol_freeze] {message}", flush=True)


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
        raise RuntimeError("Frozen protected-file set differs from the CP8 runner")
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
    parts = [part.lower() for part in resolved.parts]
    if "predictions" in parts or "test" in resolved.name.lower():
        raise RuntimeError(f"CP8 validation selection forbids this input: {resolved}")


def normalize_boolean(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    normalized = series.astype(str).str.strip().str.lower()
    unexpected = set(normalized.unique()) - {"true", "false"}
    if unexpected:
        raise RuntimeError(f"Unexpected archived boolean values: {unexpected}")
    return normalized.map({"true": True, "false": False}).astype(bool)


# ============================================================
# Section 2 - Frozen selection and model verification
# ============================================================


def verify_config(config: dict[str, Any], frozen: dict[str, Any]) -> None:
    expected_scope = {
        "allowed_splits": ["train", "validation"],
        "official_test_access_allowed": False,
        "saved_official_test_prediction_access_allowed": False,
        "model_training_allowed": False,
        "robustness_or_uncertainty_allowed": False,
        "candidate_subsampling_allowed": False,
    }
    if config["scope"] != expected_scope:
        raise RuntimeError("CP8 validation-selection scope changed")
    if config["models"]["features"] != FEATURES_RELOCATION_COMPATIBLE:
        raise RuntimeError("CP8A relocation-compatible feature order changed")
    if config["models"]["seeds"] != [11, 22, 33, 44, 55]:
        raise RuntimeError("CP8 fixed seed repetitions changed")
    if config["positioning"]["branch"] != "HYBRID":
        raise RuntimeError("CP8 primary branch changed")
    if frozen["rss"]["method"] != "knn" or int(frozen["rss"]["k"]) != 21:
        raise RuntimeError("Frozen CP1 RSS estimator changed")
    if frozen["rtt"]["loss"] != "linear":
        raise RuntimeError("Frozen CP1 RTT estimator changed")
    alpha = float(frozen["hybrid"]["alpha_RSS"])
    if not np.isclose(alpha, 0.033663064739976226, rtol=0.0, atol=1e-15):
        raise RuntimeError("Frozen CP1 hybrid alpha changed")


def verify_ap_selection(config: dict[str, Any], contributions: pd.DataFrame) -> None:
    hybrid = contributions.loc[contributions["branch"] == "HYBRID"].copy()
    selected_records = {
        str(item["scenario"]): item for item in config["AP_selection"]
    }
    for scenario, group in hybrid.groupby("scenario", sort=True):
        minimum = float(group["S_measured_m_mean"].min())
        observed = group.loc[group["S_measured_m_mean"] == minimum]
        record = selected_records[str(scenario)]
        if not np.isclose(
            float(record["measured_validation_contribution_m"]),
            minimum,
            rtol=0.0,
            atol=1e-15,
        ):
            raise RuntimeError(f"Frozen measured contribution changed: {scenario}")
        observed_aps = sorted(observed["heldout_AP_id"].astype(int).tolist())
        if len(observed_aps) == 1:
            if int(record["AP_id_raw"]) != observed_aps[0]:
                raise RuntimeError(f"Frozen AP selection changed: {scenario}")
        else:
            if observed_aps != list(map(int, record["tied_AP_ids"])):
                raise RuntimeError(f"Frozen AP tie changed: {scenario}")
            if record["status"] != "unavailable_exact_measured_validation_tie":
                raise RuntimeError("Office tie was not preserved as unavailable")


def selected_model_records(
    config: dict[str, Any],
    training: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for selection in config["AP_selection"]:
        if selection.get("AP_id_raw") is None:
            continue
        scenario = str(selection["scenario"])
        ap_id = int(selection["AP_id_raw"])
        selected = training.loc[
            (training["scenario"] == scenario)
            & (training["heldout_AP_id"].astype(int) == ap_id)
        ].copy()
        rows.append(selected)
    records = pd.concat(rows, ignore_index=True)
    expected = len(rows) * 5 * 2
    if len(records) != expected:
        raise RuntimeError(f"Expected {expected} selected CP8A model records")
    if set(records["seed"].astype(int)) != {11, 22, 33, 44, 55}:
        raise RuntimeError("Selected CP8A model seeds are incomplete")
    if set(records["modality"]) != {"RSS", "RTT"}:
        raise RuntimeError("Selected CP8A model modalities are incomplete")
    exact = {
        "representation": "relocation_compatible_wall_context_geometry",
        "source_population": "original_joint_valid_wall_context_rows",
        "fitting_level": "AP_RP_geometry_after_runtime_aggregation",
        "sample_weighting": "none",
        "status": "complete",
    }
    for field, value in exact.items():
        if not (records[field] == value).all():
            raise RuntimeError(f"Selected CP8A model provenance changed: {field}")
    for encoded in records["features"]:
        if ast.literal_eval(str(encoded)) != FEATURES_RELOCATION_COMPATIBLE:
            raise RuntimeError("Selected model feature schema differs from CP8A")
    records["model_sha256"] = records["best_model_path"].map(
        lambda relative: sha256_file(PROJECT_ROOT / str(relative))
    )
    return records.sort_values(
        ["scenario", "heldout_AP_id", "seed", "modality"]
    ).reset_index(drop=True)


def verify_selected_ap_coordinates(prepared, config: dict[str, Any]) -> None:
    links = pd.concat([prepared.rss_train, prepared.rss_val], ignore_index=True)
    for selection in config["AP_selection"]:
        if selection.get("AP_id_raw") is None:
            continue
        selected = links.loc[
            (links["scenario"] == selection["scenario"])
            & (links["AP_id_raw"].astype(int) == int(selection["AP_id_raw"]))
        ][["AP_x", "AP_y"]].drop_duplicates()
        expected = np.array(
            [selection["original_AP_x_grid"], selection["original_AP_y_grid"]],
            dtype=float,
        )
        if len(selected) != 1 or not np.allclose(
            selected.iloc[0].to_numpy(dtype=float),
            expected,
            rtol=0.0,
            atol=1e-12,
        ):
            raise RuntimeError(
                f"Frozen original AP coordinate changed: {selection['scenario']}"
            )


# ============================================================
# Section 3 - Controls and comparison-population freeze
# ============================================================


def compare_to_cp8a_origin(
    reconstructed: pd.DataFrame,
    archived: pd.DataFrame,
    *,
    scenario: str,
    ap_id: int,
    seed: int,
) -> float:
    saved = archived.loc[
        (archived["scenario"] == scenario)
        & (archived["heldout_AP_id"].astype(int) == ap_id)
        & (archived["seed"].astype(int) == seed)
        & (archived["branch"] == "HYBRID")
        & (archived["condition"] == "C_twin")
    ].copy()
    saved["success"] = normalize_boolean(saved["success"])
    merged = reconstructed.merge(
        saved[
            [
                "rp_key",
                "estimate_x_m",
                "estimate_y_m",
                "success",
            ]
        ],
        on="rp_key",
        how="outer",
        suffixes=("_new", "_cp8a"),
        validate="one_to_one",
        indicator=True,
    )
    if not (merged["_merge"] == "both").all():
        raise RuntimeError("Twin-origin RP domain differs from CP8A origin")
    if not (
        merged["success_new"].astype(bool) == merged["success_cp8a"].astype(bool)
    ).all():
        raise RuntimeError("Twin-origin success differs from CP8A origin")
    successful = merged["success_new"].astype(bool)
    differences = np.abs(
        merged.loc[
            successful,
            ["estimate_x_m_new", "estimate_y_m_new"],
        ].to_numpy(dtype=float)
        - merged.loc[
            successful,
            ["estimate_x_m_cp8a", "estimate_y_m_cp8a"],
        ].to_numpy(dtype=float)
    )
    maximum = float(differences.max()) if differences.size else 0.0
    if maximum > 1e-12:
        raise RuntimeError(f"Twin-origin reconstruction differs by {maximum} m")
    return maximum


def build_controls_and_population(
    prepared,
    config: dict[str, Any],
    frozen: dict[str, Any],
    model_records: pd.DataFrame,
    walls_by_scenario: dict,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    features = config["models"]["features"]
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
    archived_estimates = pd.read_csv(
        PROJECT_ROOT / "outputs" / "cp8a" / "hybrid_positioning_estimates_per_seed.csv"
    )
    estimate_frames: list[pd.DataFrame] = []
    audit_rows: list[dict[str, Any]] = []
    domain_frames: list[pd.DataFrame] = []
    controls_by_scenario: dict[str, list[tuple[str, int, pd.DataFrame]]] = {}

    for selection in config["AP_selection"]:
        scenario = str(selection["scenario"])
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
        measured = run_frozen_positioning_branches(
            reference_all,
            rss_query_all,
            rtt_query_all,
            scenario_rps,
            frozen,
        )["HYBRID"]
        controls_by_scenario[scenario] = [("measured_status_quo", -1, measured)]
        saved_measured = measured.copy()
        saved_measured.insert(0, "seed", -1)
        saved_measured.insert(0, "control", "measured_status_quo")
        estimate_frames.append(saved_measured)

        if selection.get("AP_id_raw") is None:
            continue
        ap_id = int(selection["AP_id_raw"])
        reference_heldout = reference_all.loc[
            reference_all["AP_id_raw"].astype(int) == ap_id
        ].reset_index(drop=True)
        rss_query_heldout = rss_query_all.loc[
            rss_query_all["AP_id_raw"].astype(int) == ap_id
        ].reset_index(drop=True)
        rtt_query_heldout = rtt_query_all.loc[
            rtt_query_all["AP_id_raw"].astype(int) == ap_id
        ].reset_index(drop=True)
        for domain, frame in [
            ("reference_RSS", reference_heldout),
            ("validation_query_RSS", rss_query_heldout),
            ("validation_query_RTT", rtt_query_heldout),
        ]:
            saved = frame[
                [
                    "scenario",
                    "rp_key",
                    "AP_id_raw",
                    "RX_x",
                    "RX_y",
                ]
            ].copy()
            saved.insert(1, "link_domain", domain)
            domain_frames.append(saved)

        original_x = float(selection["original_AP_x_grid"])
        original_y = float(selection["original_AP_y_grid"])
        origin_reference = relocate_observed_links(
            reference_heldout,
            candidate_x_grid=original_x,
            candidate_y_grid=original_y,
            walls_by_scenario=walls_by_scenario,
        )
        origin_rss_query = relocate_observed_links(
            rss_query_heldout,
            candidate_x_grid=original_x,
            candidate_y_grid=original_y,
            walls_by_scenario=walls_by_scenario,
        )
        origin_rtt_query = relocate_observed_links(
            rtt_query_heldout,
            candidate_x_grid=original_x,
            candidate_y_grid=original_y,
            walls_by_scenario=walls_by_scenario,
        )
        for original, regenerated in [
            (reference_heldout, origin_reference),
            (rss_query_heldout, origin_rss_query),
            (rtt_query_heldout, origin_rtt_query),
        ]:
            maximum = float(
                np.abs(
                    original[features].to_numpy(dtype=float)
                    - regenerated[features].to_numpy(dtype=float)
                ).max()
            )
            if maximum > 1e-12:
                raise RuntimeError(
                    f"Original-coordinate feature regeneration differs by {maximum}"
                )

        for seed in config["models"]["seeds"]:
            records = model_records.loc[
                (model_records["scenario"] == scenario)
                & (model_records["heldout_AP_id"].astype(int) == ap_id)
                & (model_records["seed"].astype(int) == int(seed))
            ]
            booster_by_modality = {}
            for modality in ["RSS", "RTT"]:
                record = records.loc[records["modality"] == modality].iloc[0]
                booster_by_modality[modality] = load_best_booster(
                    PROJECT_ROOT / str(record["best_model_path"]),
                    expected_rounds=int(record["best_iteration"]) + 1,
                )
            ref_structural, twin_reference = predict_observed_heldout_links(
                booster_by_modality["RSS"],
                origin_reference,
                features,
                modality="RSS",
                split="train_reference",
                seed=int(seed),
            )
            rss_structural, twin_rss = predict_observed_heldout_links(
                booster_by_modality["RSS"],
                origin_rss_query,
                features,
                modality="RSS",
                split="validation_query",
                seed=int(seed),
            )
            rtt_structural, twin_rtt = predict_observed_heldout_links(
                booster_by_modality["RTT"],
                origin_rtt_query,
                features,
                modality="RTT",
                split="validation_query",
                seed=int(seed),
            )
            structural_match = (
                observed_link_keys(ref_structural) == observed_link_keys(reference_heldout)
                and observed_link_keys(rss_structural)
                == observed_link_keys(rss_query_heldout)
                and observed_link_keys(rtt_structural)
                == observed_link_keys(rtt_query_heldout)
            )
            if not structural_match:
                raise RuntimeError("Twin-origin structural link domain changed")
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
            origin = run_frozen_positioning_branches(
                reference_c,
                rss_c,
                rtt_c,
                scenario_rps,
                frozen,
            )["HYBRID"]
            maximum_difference = compare_to_cp8a_origin(
                origin,
                archived_estimates,
                scenario=scenario,
                ap_id=ap_id,
                seed=int(seed),
            )
            controls_by_scenario[scenario].append(("twin_origin", int(seed), origin))
            saved_origin = origin.copy()
            saved_origin.insert(0, "seed", int(seed))
            saved_origin.insert(0, "control", "twin_origin")
            estimate_frames.append(saved_origin)
            audit_rows.append(
                {
                    "scenario": scenario,
                    "selected_AP_id": ap_id,
                    "seed": int(seed),
                    "structural_domains_match": structural_match,
                    "max_abs_position_difference_vs_CP8A_m": maximum_difference,
                    "n_reference_RSS_nonfinite": int(
                        (~ref_structural["prediction_finite"].astype(bool)).sum()
                    ),
                    "n_query_RSS_nonfinite": int(
                        (~rss_structural["prediction_finite"].astype(bool)).sum()
                    ),
                    "n_query_RTT_nonfinite": int(
                        (~rtt_structural["prediction_finite"].astype(bool)).sum()
                    ),
                    "n_query_RTT_nonpositive": int(
                        (
                            rtt_structural["prediction_finite"].astype(bool)
                            & (rtt_structural["predicted_value"] <= 0.0)
                        ).sum()
                    ),
                    **source_audit,
                }
            )

    membership_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    for selection in config["AP_selection"]:
        scenario = str(selection["scenario"])
        scenario_rps = prepared.val_rps.loc[
            prepared.val_rps["scenario"] == scenario
        ].reset_index(drop=True)
        controls = controls_by_scenario[scenario]
        for rp in scenario_rps.itertuples(index=False):
            statuses = []
            for _, _, estimates in controls:
                selected = estimates.loc[estimates["rp_key"] == rp.rp_key]
                if len(selected) != 1:
                    raise RuntimeError("Control estimate RP identity is incomplete")
                statuses.append(bool(selected["success"].iloc[0]))
            available = selection.get("AP_id_raw") is not None
            included = bool(available and all(statuses) and len(controls) == 6)
            membership_rows.append(
                {
                    "scenario": scenario,
                    "rp_key": str(rp.rp_key),
                    "RP_x_m": float(rp.RP_x_m),
                    "RP_y_m": float(rp.RP_y_m),
                    "n_required_control_estimates": 6 if available else 0,
                    "n_successful_control_estimates": int(sum(statuses)),
                    "included_in_frozen_population": included,
                    "exclusion_reason": (
                        ""
                        if included
                        else (
                            "unavailable_AP_selection_tie"
                            if not available
                            else "control_positioning_failure"
                        )
                    ),
                }
            )
        frozen_keys = {
            row["rp_key"]
            for row in membership_rows
            if row["scenario"] == scenario
            and row["included_in_frozen_population"]
        }
        if selection.get("AP_id_raw") is None:
            continue
        if not frozen_keys:
            raise RuntimeError(f"No frozen comparison population for {scenario}")
        for control, seed, estimates in controls:
            metrics, _, failures = evaluate_on_frozen_population(
                estimates,
                frozen_keys,
            )
            if not failures.empty:
                raise RuntimeError(f"Control failure entered frozen population: {scenario}")
            metric_rows.append(
                {
                    "scenario": scenario,
                    "control": control,
                    "seed": seed,
                    **metrics,
                }
            )
    metrics = pd.DataFrame(metric_rows)
    summary_rows: list[dict[str, Any]] = []
    for keys, group in metrics.groupby(["scenario", "control"], sort=True):
        scenario, control = keys
        values = group["RMSE_m"].to_numpy(dtype=float)
        summary_rows.append(
            {
                "scenario": scenario,
                "control": control,
                "n_repetitions": int(len(values)),
                "n_frozen_population_RPs": int(
                    group["n_frozen_population_RPs"].iloc[0]
                ),
                "n_failures_across_repetitions": int(group["n_failed_RPs"].sum()),
                "RMSE_m_mean": float(values.mean()),
                "RMSE_m_std": (
                    float(values.std(ddof=1)) if len(values) > 1 else 0.0
                ),
                "status": "defined",
            }
        )
    return (
        pd.concat(estimate_frames, ignore_index=True),
        metrics,
        pd.DataFrame(summary_rows),
        pd.DataFrame(membership_rows),
        pd.DataFrame(audit_rows),
        pd.concat(domain_frames, ignore_index=True),
    )


# ============================================================
# Section 4 - Freeze execution
# ============================================================


def main() -> None:
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"CP8 freeze output already exists: {OUTPUT_DIR}")
    config = load_json(CONFIG_PATH)
    protected_hashes = verify_protected_files(config)
    frozen = load_json(PROTECTED_PATHS["outputs/cp1/frozen_positioning_config.json"])
    verify_config(config, frozen)

    log("Loading validation-side data and verifying frozen AP selections...")
    prepared = prepare_cp6_data(REFERENCE_REPO)
    for path in prepared.input_paths:
        verify_no_forbidden_path(path)
    contributions = pd.read_csv(
        PROTECTED_PATHS["outputs/cp7/fixed_population_contribution_multiseed.csv"]
    )
    verify_ap_selection(config, contributions)
    verify_selected_ap_coordinates(prepared, config)
    training = pd.read_csv(PROTECTED_PATHS["outputs/cp8a/training_runs.csv"])
    model_records = selected_model_records(config, training)

    candidate_inventory = build_frozen_candidate_inventory(
        prepared.train_rps,
        prepared.val_rps,
        config["AP_selection"],
        config["candidate_domain"]["expected_support"],
    )
    verify_no_candidate_existing_ap_overlap(
        candidate_inventory,
        pd.concat([prepared.rss_train, prepared.rss_val], ignore_index=True),
    )
    OUTPUT_DIR.mkdir(parents=True)
    candidate_path = OUTPUT_DIR / "frozen_candidate_inventory.csv"
    protocol_path = OUTPUT_DIR / "frozen_protocol.json"
    model_path = OUTPUT_DIR / "frozen_model_inventory.csv"
    candidate_inventory.to_csv(candidate_path, index=False)
    model_records.to_csv(model_path, index=False)
    save_json(protocol_path, config)
    protocol_freeze_manifest = {
        "checkpoint": "8_validation_selection",
        "stage": "protocol_and_candidate_inventory_frozen_before_scoring",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "configuration_sha256": sha256_file(CONFIG_PATH),
        "frozen_protocol_sha256": sha256_file(protocol_path),
        "candidate_inventory_sha256": sha256_file(candidate_path),
        "model_inventory_sha256": sha256_file(model_path),
        "candidate_counts": candidate_inventory.groupby("scenario").size().to_dict(),
        "n_candidates_total": int(len(candidate_inventory)),
        "n_candidates_authorized_for_evaluation": int(
            candidate_inventory["candidate_evaluation_authorized"].sum()
        ),
        "candidate_performance_computed": False,
        "official_test_artifacts_accessed": False,
        "models_trained": 0,
        "robustness_or_uncertainty_performed": False,
        "protected_sha256": protected_hashes,
    }
    save_json(OUTPUT_DIR / "protocol_freeze_manifest.json", protocol_freeze_manifest)
    log(
        f"Candidate inventory frozen: {len(candidate_inventory)} total, "
        f"{protocol_freeze_manifest['n_candidates_authorized_for_evaluation']} "
        "authorized"
    )

    log("Constructing measured status quo and twin-origin controls...")
    walls = load_wall_geometries(PROTECTED_PATHS["reference_vector_floorplans.json"])
    (
        control_estimates,
        control_metrics,
        control_summary,
        membership,
        source_audit,
        link_domains,
    ) = build_controls_and_population(
        prepared,
        config,
        frozen,
        model_records,
        walls,
    )
    tables = {
        "control_positioning_estimates.csv": control_estimates,
        "control_metrics_per_repetition.csv": control_metrics,
        "control_metrics_summary.csv": control_summary,
        "frozen_comparison_population.csv": membership,
        "control_source_and_domain_audit.csv": source_audit,
        "frozen_observed_link_domains.csv": link_domains,
    }
    for filename, frame in tables.items():
        frame.to_csv(OUTPUT_DIR / filename, index=False)
    manifest = {
        "checkpoint": "8_validation_selection",
        "stage": "candidate_independent_controls_and_population_frozen",
        "status": "frozen_ready_for_candidate_scoring",
        "command": " ".join(sys.argv),
        "started_utc": started_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": float(time.perf_counter() - started),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "platform": platform.platform(),
        },
        "protocol_freeze_manifest_sha256": sha256_file(
            OUTPUT_DIR / "protocol_freeze_manifest.json"
        ),
        "frozen_files_sha256": {
            "frozen_protocol.json": sha256_file(protocol_path),
            "frozen_candidate_inventory.csv": sha256_file(candidate_path),
            "frozen_model_inventory.csv": sha256_file(model_path),
            **{
                name: sha256_file(OUTPUT_DIR / name) for name in tables
            },
        },
        "implementation_sha256": {
            "experiments/freeze_cp8_relocation_validation_protocol.py": sha256_file(
                Path(__file__)
            ),
            "planning/relocation_validation_selection.py": sha256_file(
                PROJECT_ROOT / "planning" / "relocation_validation_selection.py"
            ),
        },
        "input_paths": [str(path) for path in prepared.input_paths]
        + [str(path) for path in PROTECTED_PATHS.values()],
        "official_test_artifacts_accessed": False,
        "saved_official_test_predictions_accessed": False,
        "models_trained": 0,
        "candidate_performance_computed": False,
        "robustness_or_uncertainty_performed": False,
        "comparison_population_counts": (
            membership.loc[membership["included_in_frozen_population"]]
            .groupby("scenario")
            .size()
            .to_dict()
        ),
    }
    save_json(OUTPUT_DIR / "selection_input_freeze_manifest.json", manifest)
    log(
        f"Freeze complete in {manifest['elapsed_seconds']:.1f} seconds; "
        "candidate scoring not started"
    )


if __name__ == "__main__":
    main()
