# ============================================================
# experiments/run_cp7_heldout_ap_rss_map_synthesis.py
# ------------------------------------------------------------
# Purpose:
# - Synthesize one held-out AP's RSS at both measured reference and validation
#   query links using the completed CP6 frozen models.
# - Compare measured and synthesized positioning contribution using frozen CP1
#   RSS and hybrid positioning.
#
# Scientific protocol:
# - Read training/validation and completed CP6 artifacts only.
# - Preserve measured observed-link identities without visibility inference.
# - Never copy measured held-out RSS into condition C.
# - Use a single fixed RP population for every AP in cross-AP comparisons.
# ============================================================

"""Run CP7 held-out-AP RSS reference/query map-synthesis validation."""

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
    BRANCHES,
    CONDITIONS,
    aggregate_contributions,
    aggregate_rankings,
    attach_model_features,
    build_rss_conditions,
    compare_condition_estimates,
    compute_fixed_contributions_and_ranking,
    estimate_rss_conditions,
    fixed_population_membership,
    load_best_booster,
    predict_rss_links,
)
from positioning.hybrid_fusion import align_estimates, fuse_aligned  # noqa: E402
from positioning.unseen_ap_validation import (  # noqa: E402
    FEATURES_WALL_CONTEXT,
    prepare_cp6_data,
    scenario_ap_inventory,
)


PROTECTED_PATHS = {
    "config/cp6_unseen_ap_validation.json": PROJECT_ROOT
    / "config"
    / "cp6_unseen_ap_validation.json",
    "outputs/cp6/run_manifest.json": PROJECT_ROOT
    / "outputs"
    / "cp6"
    / "run_manifest.json",
    "outputs/cp6/training_runs.csv": PROJECT_ROOT
    / "outputs"
    / "cp6"
    / "training_runs.csv",
    "outputs/cp6/heldout_link_residuals.csv": PROJECT_ROOT
    / "outputs"
    / "cp6"
    / "heldout_link_residuals.csv",
    "outputs/cp6/positioning_estimates_per_seed.csv": PROJECT_ROOT
    / "outputs"
    / "cp6"
    / "positioning_estimates_per_seed.csv",
    "outputs/cp1/frozen_positioning_config.json": PROJECT_ROOT
    / "outputs"
    / "cp1"
    / "frozen_positioning_config.json",
    "positioning/data_preparation.py": PROJECT_ROOT
    / "positioning"
    / "data_preparation.py",
    "positioning/rss_knn.py": PROJECT_ROOT / "positioning" / "rss_knn.py",
    "positioning/hybrid_fusion.py": PROJECT_ROOT
    / "positioning"
    / "hybrid_fusion.py",
    "positioning/metrics.py": PROJECT_ROOT / "positioning" / "metrics.py",
    "positioning/unseen_ap_validation.py": PROJECT_ROOT
    / "positioning"
    / "unseen_ap_validation.py",
    "experiments/run_cp6_unseen_ap_validation.py": PROJECT_ROOT
    / "experiments"
    / "run_cp6_unseen_ap_validation.py",
}


def log(message: str) -> None:
    print(f"[cp7_map_synthesis] {message}", flush=True)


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


def normalize_boolean(series: pd.Series) -> pd.Series:
    """Normalize archived CSV boolean fields without truthy strings."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    normalized = series.astype(str).str.strip().str.lower()
    allowed = {"true", "false"}
    unexpected = set(normalized.unique()) - allowed
    if unexpected:
        raise RuntimeError(f"Unexpected archived boolean values: {unexpected}")
    return normalized.map({"true": True, "false": False}).astype(bool)


def verify_protected_files(config: dict[str, Any]) -> dict[str, str]:
    expected = config["protected_sha256"]
    if set(expected) != set(PROTECTED_PATHS):
        raise RuntimeError("CP7 protected-file set does not match the runner")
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
    if "predictions" in [part.lower() for part in resolved.parts]:
        raise RuntimeError(f"CP7 forbids saved prediction path: {resolved}")
    if "test" in resolved.name.lower():
        raise RuntimeError(f"CP7 forbids official-test path: {resolved}")


def verify_config(config: dict[str, Any], frozen: dict[str, Any]) -> None:
    if config["scope"] != {
        "allowed_splits": ["train", "validation"],
        "official_test_access_allowed": False,
        "model_training_allowed": False,
        "link_visibility_inference_allowed": False,
    }:
        raise RuntimeError("CP7 scientific scope changed")
    if config["seeds"] != [11, 22, 33, 44, 55]:
        raise RuntimeError("CP7 seed repetitions changed")
    if config["features"] != FEATURES_WALL_CONTEXT:
        raise RuntimeError("Frozen 21-feature schema or order changed")
    if config["positioning"]["branches"] != BRANCHES:
        raise RuntimeError("CP7 branch set changed")
    if int(frozen["rss"]["k"]) != 21 or frozen["rss"]["method"] != "knn":
        raise RuntimeError("Frozen CP1 RSS method changed")
    alpha = float(frozen["hybrid"]["alpha_RSS"])
    if not np.isclose(alpha, 0.033663064739976226, rtol=0.0, atol=1e-15):
        raise RuntimeError("Frozen CP1 hybrid alpha changed")


def verify_cp6_provenance(
    manifest: dict[str, Any],
    training: pd.DataFrame,
    inventory: pd.DataFrame,
    seeds: list[int],
) -> pd.DataFrame:
    """Verify archived models are the completed held-out-AP repetitions."""
    if manifest.get("status") != "complete":
        raise RuntimeError("CP6 manifest is not complete")
    if manifest.get("official_test_artifacts_accessed") is not False:
        raise RuntimeError("CP6 manifest does not attest test exclusion")
    if manifest.get("saved_AP_Twin_predictions_accessed") is not False:
        raise RuntimeError("CP6 manifest does not attest prediction exclusion")
    rss = training.loc[training["modality"] == "RSS"].copy()
    expected = {
        (str(row.scenario), int(row.AP_id_raw), int(seed))
        for row in inventory.itertuples(index=False)
        for seed in seeds
    }
    observed = set(
        zip(
            rss["scenario"].astype(str),
            rss["heldout_AP_id"].astype(int),
            rss["seed"].astype(int),
        )
    )
    if observed != expected or len(rss) != len(expected):
        raise RuntimeError("CP6 RSS model inventory is incomplete or duplicated")
    exact_fields = {
        "source_population": "original_joint_valid_wall_context_rows",
        "fitting_level": "AP_RP_geometry_after_runtime_aggregation",
        "sample_weighting": "none",
        "representation": "wall_context_geometry",
        "status": "complete",
    }
    for field, expected_value in exact_fields.items():
        if not (rss[field] == expected_value).all():
            raise RuntimeError(f"CP6 model provenance changed: {field}")
    for column in ["n_removed_fit_geometry", "n_removed_early_geometry"]:
        if not (rss[column].astype(int) > 0).all():
            raise RuntimeError(f"Held-out AP was not removed according to {column}")
    if not (
        rss["n_fit_geometry_before_holdout"].astype(int)
        - rss["n_fit_geometry_after_holdout"].astype(int)
        == rss["n_removed_fit_geometry"].astype(int)
    ).all():
        raise RuntimeError("CP6 fit-removal provenance is inconsistent")
    if not (
        rss["n_early_geometry_before_holdout"].astype(int)
        - rss["n_early_geometry_after_holdout"].astype(int)
        == rss["n_removed_early_geometry"].astype(int)
    ).all():
        raise RuntimeError("CP6 early-stopping removal provenance is inconsistent")
    return rss.sort_values(["scenario", "heldout_AP_id", "seed"]).reset_index(
        drop=True
    )


def observed_link_keys(frame: pd.DataFrame) -> set[tuple[str, str, int]]:
    keys = ["scenario", "rp_key", "AP_id_raw"]
    return set(
        (str(row.scenario), str(row.rp_key), int(row.AP_id_raw))
        for row in frame[keys].itertuples(index=False)
    )


def select_cp6_rtt_estimate(
    archived: pd.DataFrame,
    scenario: str,
    ap_id: int,
    seed: int,
    condition: str,
) -> pd.DataFrame:
    selected = archived.loc[
        (archived["scenario"] == scenario)
        & (archived["heldout_AP_id"].astype(int) == int(ap_id))
        & (archived["seed"].astype(int) == int(seed))
        & (archived["branch"] == "RTT")
        & (archived["condition"] == condition)
    ].copy()
    if selected.empty or selected.duplicated("rp_key").any():
        raise RuntimeError(
            f"Missing/duplicate CP6 RTT estimates: {scenario}/AP{ap_id}/"
            f"seed{seed}/{condition}"
        )
    selected["success"] = normalize_boolean(selected["success"])
    selected = selected.rename(columns={"rp_scenario": "scenario_for_rp"})
    if not (selected["scenario_for_rp"] == scenario).all():
        raise RuntimeError("Archived RTT RP scenario disagrees with held-out scenario")
    return selected[
        [
            "scenario_for_rp",
            "rp_key",
            "true_x_m",
            "true_y_m",
            "estimate_x_m",
            "estimate_y_m",
            "success",
        ]
    ].rename(columns={"scenario_for_rp": "scenario"})


def verify_against_cp6_estimates(
    observed: pd.DataFrame,
    archived: pd.DataFrame,
    *,
    scenario: str,
    ap_id: int,
    seed: int,
    branch: str,
    condition: str,
) -> float:
    """Require reconstructed CP7 A/B estimates to equal archived CP6 A/B."""
    selected = archived.loc[
        (archived["scenario"] == scenario)
        & (archived["heldout_AP_id"].astype(int) == int(ap_id))
        & (archived["seed"].astype(int) == int(seed))
        & (archived["branch"] == branch)
        & (archived["condition"] == condition)
    ].copy()
    selected["success"] = normalize_boolean(selected["success"])
    selected = selected.rename(columns={"rp_scenario": "scenario_for_rp"})
    merged = observed.merge(
        selected[
            [
                "scenario_for_rp",
                "rp_key",
                "estimate_x_m",
                "estimate_y_m",
                "success",
            ]
        ],
        left_on=["scenario", "rp_key"],
        right_on=["scenario_for_rp", "rp_key"],
        how="outer",
        suffixes=("_new", "_cp6"),
        validate="one_to_one",
        indicator=True,
    )
    if not (merged["_merge"] == "both").all():
        raise RuntimeError("CP7 A/B estimate RP domain differs from CP6")
    if not (
        merged["success_new"].astype(bool) == merged["success_cp6"].astype(bool)
    ).all():
        raise RuntimeError("CP7 A/B success status differs from frozen CP6")
    successful = merged["success_new"].astype(bool)
    differences = np.abs(
        merged.loc[
            successful,
            ["estimate_x_m_new", "estimate_y_m_new"],
        ].to_numpy(dtype=float)
        - merged.loc[
            successful,
            ["estimate_x_m_cp6", "estimate_y_m_cp6"],
        ].to_numpy(dtype=float)
    )
    maximum = float(differences.max()) if differences.size else 0.0
    if maximum > 1e-12:
        raise RuntimeError(f"CP7 reconstructed A/B estimate differs by {maximum}")
    return maximum


def verify_query_predictions(
    structural: pd.DataFrame,
    residuals: pd.DataFrame,
    *,
    scenario: str,
    ap_id: int,
    seed: int,
) -> float:
    selected = residuals.loc[
        (residuals["heldout_scenario"] == scenario)
        & (residuals["heldout_AP_id"].astype(int) == int(ap_id))
        & (residuals["seed"].astype(int) == int(seed))
        & (residuals["modality"] == "RSS")
    ].copy()
    merged = structural.merge(
        selected[["scenario", "rp_key", "AP_id_raw", "predicted_value"]],
        on=["scenario", "rp_key", "AP_id_raw"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not (merged["_merge"] == "both").all():
        raise RuntimeError("CP7 query prediction domain differs from CP6 residuals")
    difference = np.abs(
        merged["predicted_RSS_dBm"].to_numpy(dtype=float)
        - merged["predicted_value"].to_numpy(dtype=float)
    )
    maximum = float(difference.max()) if len(difference) else 0.0
    if maximum > 1e-12:
        raise RuntimeError(f"Reloaded CP6 query prediction differs by {maximum}")
    return maximum


def write_tables(output_dir: Path, tables: dict[str, pd.DataFrame]) -> None:
    for filename, frame in tables.items():
        frame.to_csv(output_dir / filename, index=False)


def run(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    config_path = Path(args.config).resolve()
    config = load_json(config_path)
    protected_hashes = verify_protected_files(config)
    frozen = load_json(PROTECTED_PATHS["outputs/cp1/frozen_positioning_config.json"])
    verify_config(config, frozen)

    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"CP7 output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    log("Loading training/validation data and validating CP6 provenance...")
    prepared = prepare_cp6_data(REFERENCE_REPO)
    for path in prepared.input_paths:
        verify_no_forbidden_path(path)
    inventory = scenario_ap_inventory(prepared)
    seeds = [int(value) for value in config["seeds"]]
    training = pd.read_csv(PROTECTED_PATHS["outputs/cp6/training_runs.csv"])
    residuals = pd.read_csv(
        PROTECTED_PATHS["outputs/cp6/heldout_link_residuals.csv"]
    )
    cp6_estimates = pd.read_csv(
        PROTECTED_PATHS["outputs/cp6/positioning_estimates_per_seed.csv"]
    )
    rss_training = verify_cp6_provenance(
        load_json(PROTECTED_PATHS["outputs/cp6/run_manifest.json"]),
        training,
        inventory,
        seeds,
    )

    features = list(config["features"])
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
    k = int(frozen["rss"]["k"])
    alpha = float(frozen["hybrid"]["alpha_RSS"])

    structural_frames: list[pd.DataFrame] = []
    audit_rows: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []
    estimate_frames: list[pd.DataFrame] = []
    contribution_rows: list[dict[str, Any]] = []
    total = len(inventory) * len(seeds)
    completed = 0
    for ap in inventory.itertuples(index=False):
        scenario = str(ap.scenario)
        ap_id = int(ap.AP_id_raw)
        scenario_reference = rss_reference.loc[
            rss_reference["scenario"] == scenario
        ].reset_index(drop=True)
        scenario_query = rss_query.loc[rss_query["scenario"] == scenario].reset_index(
            drop=True
        )
        scenario_rps = prepared.val_rps.loc[
            prepared.val_rps["scenario"] == scenario
        ].reset_index(drop=True)
        reference_heldout = scenario_reference.loc[
            scenario_reference["AP_id_raw"].astype(int) == ap_id
        ].reset_index(drop=True)
        query_heldout = scenario_query.loc[
            scenario_query["AP_id_raw"].astype(int) == ap_id
        ].reset_index(drop=True)
        if reference_heldout.empty or query_heldout.empty:
            raise RuntimeError(f"Held-out RSS link domain unavailable: {scenario}/AP{ap_id}")

        for seed in seeds:
            completed += 1
            log(f"[{completed}/{total}] {scenario}/AP{ap_id}, seed={seed}")
            training_row = rss_training.loc[
                (rss_training["scenario"] == scenario)
                & (rss_training["heldout_AP_id"].astype(int) == ap_id)
                & (rss_training["seed"].astype(int) == seed)
            ].iloc[0]
            model_path = PROJECT_ROOT / str(training_row["best_model_path"])
            verify_no_forbidden_path(model_path)
            booster = load_best_booster(
                model_path,
                expected_rounds=int(training_row["best_iteration"]) + 1,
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
            reference_structural.insert(1, "heldout_AP_id", ap_id)
            query_structural.insert(1, "heldout_AP_id", ap_id)
            reference_structural_match = observed_link_keys(reference_structural) == (
                observed_link_keys(reference_heldout)
            )
            query_structural_match = observed_link_keys(query_structural) == (
                observed_link_keys(query_heldout)
            )
            if not reference_structural_match or not query_structural_match:
                raise RuntimeError("Condition C structural link domain differs from B")
            maximum_prediction_difference = verify_query_predictions(
                query_structural,
                residuals,
                scenario=scenario,
                ap_id=ap_id,
                seed=seed,
            )
            conditions, source_audit = build_rss_conditions(
                scenario_reference,
                scenario_query,
                twin_reference,
                twin_query,
                ap_id=ap_id,
            )
            rss_estimates = estimate_rss_conditions(
                conditions,
                scenario_rps,
                k=k,
            )
            hybrid_estimates: dict[str, pd.DataFrame] = {}
            for condition in CONDITIONS:
                rtt_estimate = select_cp6_rtt_estimate(
                    cp6_estimates,
                    scenario,
                    ap_id,
                    seed,
                    condition,
                )
                hybrid_estimates[condition] = fuse_aligned(
                    align_estimates(rss_estimates[condition], rtt_estimate),
                    alpha,
                )

            maximum_ab_difference = 0.0
            for branch, branch_estimates in [
                ("RSS", rss_estimates),
                ("HYBRID", hybrid_estimates),
            ]:
                for condition in ["A_removed", "B_measured"]:
                    maximum_ab_difference = max(
                        maximum_ab_difference,
                        verify_against_cp6_estimates(
                            branch_estimates[condition],
                            cp6_estimates,
                            scenario=scenario,
                            ap_id=ap_id,
                            seed=seed,
                            branch=branch,
                            condition=condition,
                        ),
                    )
                metrics, enriched = compare_condition_estimates(branch_estimates)
                contribution_rows.append(
                    {
                        "scenario": scenario,
                        "heldout_AP_id": ap_id,
                        "seed": seed,
                        "branch": branch,
                        **metrics,
                    }
                )
                enriched = enriched.rename(columns={"scenario": "rp_scenario"})
                enriched.insert(0, "branch", branch)
                enriched.insert(0, "seed", seed)
                enriched.insert(0, "heldout_AP_id", ap_id)
                enriched.insert(0, "scenario", scenario)
                estimate_frames.append(enriched)

            audit_rows.append(
                {
                    "scenario": scenario,
                    "heldout_AP_id": ap_id,
                    "seed": seed,
                    "reference_structural_domain_match": reference_structural_match,
                    "query_structural_domain_match": query_structural_match,
                    "n_reference_twin_invalid_for_positioning": int(
                        (~reference_structural["positioning_usable"]).sum()
                    ),
                    "n_query_twin_invalid_for_positioning": int(
                        (~query_structural["positioning_usable"]).sum()
                    ),
                    "max_abs_query_prediction_difference_vs_CP6": (
                        maximum_prediction_difference
                    ),
                    "max_abs_A_B_position_difference_vs_CP6_m": maximum_ab_difference,
                    **source_audit,
                }
            )
            provenance_rows.append(
                {
                    "scenario": scenario,
                    "heldout_AP_id": ap_id,
                    "seed": seed,
                    "model_path": str(model_path.relative_to(PROJECT_ROOT)),
                    "model_sha256": sha256_file(model_path),
                    "best_iteration": int(training_row["best_iteration"]),
                    "n_removed_fit_geometry": int(
                        training_row["n_removed_fit_geometry"]
                    ),
                    "n_removed_early_geometry": int(
                        training_row["n_removed_early_geometry"]
                    ),
                    "source_population": training_row["source_population"],
                    "fitting_level": training_row["fitting_level"],
                }
            )
            structural_frames.extend([reference_structural, query_structural])

    estimates = pd.concat(estimate_frames, ignore_index=True).sort_values(
        ["scenario", "heldout_AP_id", "seed", "branch", "condition", "rp_key"]
    )
    contributions = pd.DataFrame(contribution_rows).sort_values(
        ["scenario", "heldout_AP_id", "seed", "branch"]
    )
    fixed_memberships: list[pd.DataFrame] = []
    fixed_contributions: list[pd.DataFrame] = []
    ranking_rows: list[dict[str, Any]] = []
    for _, group in estimates.groupby(["scenario", "seed", "branch"], sort=True):
        membership = fixed_population_membership(group)
        fixed, rank_summary = compute_fixed_contributions_and_ranking(
            group,
            membership,
        )
        fixed_memberships.append(membership)
        fixed_contributions.append(fixed)
        ranking_rows.append(rank_summary)

    fixed_per_seed = pd.concat(fixed_contributions, ignore_index=True).sort_values(
        ["scenario", "heldout_AP_id", "seed", "branch"]
    )
    ranking_per_seed = pd.DataFrame(ranking_rows).sort_values(
        ["scenario", "seed", "branch"]
    )
    tables = {
        "model_provenance.csv": pd.DataFrame(provenance_rows).sort_values(
            ["scenario", "heldout_AP_id", "seed"]
        ),
        "synthesized_heldout_rss_links.csv": pd.concat(
            structural_frames,
            ignore_index=True,
        ).sort_values(["scenario", "heldout_AP_id", "seed", "split", "rp_key"]),
        "condition_source_and_domain_audit.csv": pd.DataFrame(audit_rows).sort_values(
            ["scenario", "heldout_AP_id", "seed"]
        ),
        "positioning_estimates_per_seed.csv": estimates,
        "ap_specific_contribution_per_seed.csv": contributions,
        "ap_specific_contribution_multiseed.csv": aggregate_contributions(
            contributions
        ),
        "fixed_population_membership_per_seed.csv": pd.concat(
            fixed_memberships,
            ignore_index=True,
        ).sort_values(["scenario", "seed", "branch", "rp_key"]),
        "fixed_population_contributions_and_ranks_per_seed.csv": fixed_per_seed,
        "fixed_population_contribution_multiseed.csv": aggregate_contributions(
            fixed_per_seed
        ),
        "ranking_fidelity_per_seed.csv": ranking_per_seed,
        "ranking_fidelity_multiseed.csv": aggregate_rankings(ranking_per_seed),
    }
    write_tables(output_dir, tables)

    implementation_hashes = {
        "experiments/run_cp7_heldout_ap_rss_map_synthesis.py": sha256_file(
            Path(__file__)
        ),
        "positioning/heldout_map_synthesis.py": sha256_file(
            PROJECT_ROOT / "positioning" / "heldout_map_synthesis.py"
        ),
    }
    manifest = {
        "checkpoint": 7,
        "experiment": config["experiment"],
        "status": "complete",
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
        "input_paths": [str(path) for path in prepared.input_paths]
        + [str(path) for path in PROTECTED_PATHS.values()],
        "n_scenario_scoped_APs": int(len(inventory)),
        "seeds": seeds,
        "n_CP6_models_reused": int(len(provenance_rows)),
        "models_trained": 0,
        "official_test_artifacts_accessed": False,
        "saved_official_test_predictions_accessed": False,
        "standalone_RTT_positioning_rerun": False,
        "condition_C_measured_heldout_RSS_rows": int(
            tables["condition_source_and_domain_audit.csv"][
                [
                    "n_C_reference_measured_heldout_RSS_rows",
                    "n_C_query_measured_heldout_RSS_rows",
                ]
            ].to_numpy(dtype=int).sum()
        ),
        "output_rows": {
            name: int(len(frame)) for name, frame in tables.items()
        },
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
        default=str(PROJECT_ROOT / "config" / "cp7_heldout_ap_rss_map_synthesis.json"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "outputs" / "cp7"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
