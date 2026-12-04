# ============================================================
# experiments/run_cp6_unseen_ap_validation.py
# ------------------------------------------------------------
# Purpose:
# - Retrain the frozen geometry-level XGB wall-context AP-Twin while holding
#   out every scenario-scoped AP in turn.
# - Measure held-out-link fidelity and downstream positioning contribution.
#
# Scientific protocol:
# - Use original joint-valid training/validation rows, aggregate them to
#   AP-RP geometry before fit and early stopping, then remove only the held AP.
# - Use training/validation inputs only and reject test/prediction paths.
# - Preserve every specified seed; never select a best seed.
# - Apply prediction physical validity only when constructing positioning input.
# ============================================================

"""Validate unseen-AP predictions under the specified AP-Twin protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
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

from positioning.unseen_ap_validation import (  # noqa: E402
    FEATURES_WALL_CONTEXT,
    aggregate_measurement_fidelity,
    aggregate_positioning_contribution,
    aggregate_ranking_fidelity,
    build_residual_rows,
    compare_positioning_conditions,
    compute_contribution_rankings,
    fit_frozen_xgb,
    predicted_measurement_frame,
    prepare_cp6_data,
    residual_rmse,
    run_frozen_positioning_branches,
    scenario_ap_inventory,
    split_heldout_ap,
)


# ============================================================
# Section 1 - Configuration and provenance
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
}


def log(message: str) -> None:
    print(f"[cp6_unseen_ap] {message}", flush=True)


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


def verify_protected_configuration(config: dict[str, Any]) -> dict[str, str]:
    expected = config["protected_sha256"]
    if set(expected) != set(PROTECTED_PATHS):
        raise RuntimeError("Protected-file configuration does not match CP6 runner")
    observed: dict[str, str] = {}
    for label, path in PROTECTED_PATHS.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        observed[label] = sha256_file(path)
        if observed[label] != str(expected[label]).lower():
            raise RuntimeError(f"Frozen/protected file hash mismatch: {label}")
    return observed


def verify_config_semantics(config: dict[str, Any]) -> None:
    training = config["training"]
    expected_seeds = [11, 22, 33, 44, 55]
    if training["seeds"] != expected_seeds:
        raise RuntimeError("CP6 seed set changed")
    if training["features"] != FEATURES_WALL_CONTEXT:
        raise RuntimeError("Frozen 21-feature schema or order changed")
    if training["source_population"] != "original_joint_valid_wall_context_rows":
        raise RuntimeError("CP6 fitting population is not original joint-valid")
    if training["fit_level"] != "AP_RP_geometry":
        raise RuntimeError("CP6 XGBoost fit level is not geometry")
    if not training["aggregation_before_fit"]:
        raise RuntimeError("Geometry aggregation before fit is not frozen")
    if not training["aggregation_before_early_stopping"]:
        raise RuntimeError("Geometry aggregation before early stopping is not frozen")
    if training["sample_weighting"] != "none_original_unweighted_xgb_wall_context":
        raise RuntimeError("Frozen unweighted XGB specification changed")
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
        raise RuntimeError("Frozen XGB hyperparameters changed")


def reject_forbidden_input_paths(paths: tuple[Path, ...]) -> None:
    for path in paths:
        resolved = Path(path).resolve()
        lower_parts = [part.lower() for part in resolved.parts]
        if "predictions" in lower_parts or "test" in resolved.name.lower():
            raise RuntimeError(f"Forbidden CP6 input path: {resolved}")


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
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# ============================================================
# Section 2 - Completed-run checkpoint helpers
# ============================================================


def run_stem(scenario: str, ap_id: int, seed: int, modality: str) -> str:
    return f"{scenario}_AP{int(ap_id)}_seed{int(seed)}_{modality.lower()}"


def save_best_booster(path: Path, fitted) -> None:
    """Archive exactly the validation-selected boosting prefix."""
    path.parent.mkdir(parents=True, exist_ok=True)
    best_booster = fitted.model.get_booster()[: fitted.best_iteration + 1]
    best_booster.save_model(path)


def train_or_load_modality_run(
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

    if resume and all(
        path.is_file()
        for path in [record_path, residual_path, history_path, model_path]
    ):
        saved = load_json(record_path)
        if saved.get("run_signature") != signature:
            raise RuntimeError(f"Incompatible completed-run shard: {record_path}")
        return saved, pd.read_csv(residual_path)

    target = config["training"]["targets"][modality]
    evaluation_source = prepared.rss_val if modality == "RSS" else prepared.rtt_val
    fitting, early_stopping, evaluation = split_heldout_ap(
        prepared.xgb_train_joint_geometry,
        prepared.xgb_val_joint_geometry,
        scenario,
        ap_id,
        evaluation_source,
    )
    n_removed_fit = len(prepared.xgb_train_joint_geometry) - len(fitting)
    n_removed_early = len(prepared.xgb_val_joint_geometry) - len(early_stopping)
    if n_removed_fit <= 0 or n_removed_early <= 0:
        raise RuntimeError(f"Held AP unavailable in fitting populations: {scenario}/AP{ap_id}")
    if evaluation.empty:
        raise RuntimeError(f"Held AP has no valid {modality} validation geometry")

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
    record = {
        "run_signature": signature,
        "scenario": scenario,
        "heldout_AP_id": int(ap_id),
        "seed": int(seed),
        "modality": modality,
        "target": target,
        "unit": "dBm" if modality == "RSS" else "m",
        "model_family": "XGBRegressor",
        "representation": "wall_context_geometry",
        "source_population": "original_joint_valid_wall_context_rows",
        "fitting_level": "AP_RP_geometry_after_runtime_aggregation",
        "sample_weighting": "none",
        "n_fit_geometry_before_holdout": int(len(prepared.xgb_train_joint_geometry)),
        "n_early_geometry_before_holdout": int(len(prepared.xgb_val_joint_geometry)),
        "n_fit_geometry_after_holdout": int(len(fitting)),
        "n_early_geometry_after_holdout": int(len(early_stopping)),
        "n_removed_fit_geometry": int(n_removed_fit),
        "n_removed_early_geometry": int(n_removed_early),
        "n_holdout_links": int(len(residuals)),
        "n_finite_evaluated_links": int(n_finite),
        "n_nonfinite_predictions": int(len(residuals) - n_finite),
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


def save_or_load_positioning_run(
    *,
    prepared,
    frozen_positioning: dict[str, Any],
    output_dir: Path,
    signature: str,
    scenario: str,
    ap_id: int,
    seed: int,
    rss_residuals: pd.DataFrame,
    rtt_residuals: pd.DataFrame,
    resume: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    stem = f"{scenario}_AP{int(ap_id)}_seed{int(seed)}"
    shard_dir = output_dir / "positioning_shards"
    metric_path = shard_dir / f"{stem}_metrics.csv"
    estimate_path = shard_dir / f"{stem}_estimates.csv"
    metadata_path = shard_dir / f"{stem}_metadata.json"
    if resume and all(path.is_file() for path in [metric_path, estimate_path, metadata_path]):
        metadata = load_json(metadata_path)
        if metadata.get("run_signature") != signature:
            raise RuntimeError(f"Incompatible positioning shard: {metadata_path}")
        return pd.read_csv(metric_path), pd.read_csv(estimate_path)

    scenario_rps = prepared.val_rps.loc[
        prepared.val_rps["scenario"] == scenario
    ].reset_index(drop=True)
    rss_reference_all = prepared.rss_train.loc[
        prepared.rss_train["scenario"] == scenario
    ].reset_index(drop=True)
    rss_query_all = prepared.rss_val.loc[
        prepared.rss_val["scenario"] == scenario
    ].reset_index(drop=True)
    rtt_query_all = prepared.rtt_val.loc[
        prepared.rtt_val["scenario"] == scenario
    ].reset_index(drop=True)
    rss_ap_mask_ref = rss_reference_all["AP_id_raw"].astype(int) == int(ap_id)
    rss_ap_mask_query = rss_query_all["AP_id_raw"].astype(int) == int(ap_id)
    rtt_ap_mask_query = rtt_query_all["AP_id_raw"].astype(int) == int(ap_id)

    rss_reference_removed = rss_reference_all.loc[~rss_ap_mask_ref].reset_index(drop=True)
    rss_query_removed = rss_query_all.loc[~rss_ap_mask_query].reset_index(drop=True)
    rtt_query_removed = rtt_query_all.loc[~rtt_ap_mask_query].reset_index(drop=True)
    rss_measured_ap = rss_query_all.loc[rss_ap_mask_query].reset_index(drop=True)
    rtt_measured_ap = rtt_query_all.loc[rtt_ap_mask_query].reset_index(drop=True)
    rss_twin_ap = predicted_measurement_frame(
        rss_measured_ap,
        rss_residuals,
        modality="RSS",
    )
    rtt_twin_ap = predicted_measurement_frame(
        rtt_measured_ap,
        rtt_residuals,
        modality="RTT",
    )
    rss_query_twin = pd.concat([rss_query_removed, rss_twin_ap], ignore_index=True)
    rtt_query_twin = pd.concat([rtt_query_removed, rtt_twin_ap], ignore_index=True)

    condition_estimates = {
        "A_removed": run_frozen_positioning_branches(
            rss_reference_removed,
            rss_query_removed,
            rtt_query_removed,
            scenario_rps,
            frozen_positioning,
        ),
        "B_measured": run_frozen_positioning_branches(
            rss_reference_all,
            rss_query_all,
            rtt_query_all,
            scenario_rps,
            frozen_positioning,
        ),
        "C_twin": run_frozen_positioning_branches(
            rss_reference_all,
            rss_query_twin,
            rtt_query_twin,
            scenario_rps,
            frozen_positioning,
        ),
    }
    metrics, estimates = compare_positioning_conditions(condition_estimates)
    metrics.insert(0, "seed", int(seed))
    metrics.insert(0, "heldout_AP_id", int(ap_id))
    metrics.insert(0, "scenario", scenario)
    estimates = estimates.rename(columns={"scenario": "rp_scenario"})
    estimates.insert(0, "seed", int(seed))
    estimates.insert(0, "heldout_AP_id", int(ap_id))
    estimates.insert(0, "scenario", scenario)

    shard_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(metric_path, index=False)
    estimates.to_csv(estimate_path, index=False)
    save_json(
        metadata_path,
        {
            "run_signature": signature,
            "scenario": scenario,
            "heldout_AP_id": int(ap_id),
            "seed": int(seed),
            "n_RSS_twin_links_used": int(len(rss_twin_ap)),
            "n_RTT_twin_sentinel_valid_links": int(len(rtt_twin_ap)),
            "n_RTT_twin_solver_valid_links": int(
                rtt_twin_ap.get("RTT_solver_valid", pd.Series(dtype=bool)).sum()
            ),
        },
    )
    return metrics, estimates


# ============================================================
# Section 3 - Experiment
# ============================================================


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
        raise ValueError(f"Unknown scenario-scoped AP: {diagnostic_scenario}/AP{diagnostic_ap}")
    return selected


def write_final_outputs(
    output_dir: Path,
    training_records: list[dict[str, Any]],
    residual_frames: list[pd.DataFrame],
    contribution_frames: list[pd.DataFrame],
    estimate_frames: list[pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    training = pd.DataFrame(training_records).sort_values(
        ["scenario", "heldout_AP_id", "seed", "modality"]
    )
    residuals = pd.concat(residual_frames, ignore_index=True).sort_values(
        ["heldout_scenario", "heldout_AP_id", "seed", "modality", "rp_key"]
    )
    contribution = pd.concat(contribution_frames, ignore_index=True).sort_values(
        ["scenario", "heldout_AP_id", "seed", "branch"]
    )
    estimates = pd.concat(estimate_frames, ignore_index=True).sort_values(
        ["scenario", "heldout_AP_id", "seed", "branch", "condition", "rp_key"]
    )

    measurement_columns = [
        "scenario",
        "heldout_AP_id",
        "seed",
        "modality",
        "unit",
        "RMSE",
        "n_holdout_links",
        "n_finite_evaluated_links",
        "n_nonfinite_predictions",
        "status",
    ]
    measurement = training[measurement_columns].copy()
    measurement_aggregate = aggregate_measurement_fidelity(measurement)
    contribution_aggregate = aggregate_positioning_contribution(contribution)
    ranks, ranking_per_seed = compute_contribution_rankings(contribution)
    ranking_aggregate = aggregate_ranking_fidelity(ranking_per_seed)

    outputs = {
        "training_runs.csv": training,
        "heldout_link_residuals.csv": residuals,
        "measurement_fidelity_per_seed.csv": measurement,
        "measurement_fidelity_multiseed.csv": measurement_aggregate,
        "positioning_contribution_per_seed.csv": contribution,
        "positioning_contribution_multiseed.csv": contribution_aggregate,
        "positioning_estimates_per_seed.csv": estimates,
        "contribution_ranks_per_seed.csv": ranks,
        "ranking_fidelity_per_seed.csv": ranking_per_seed,
        "ranking_fidelity_multiseed.csv": ranking_aggregate,
    }
    for filename, frame in outputs.items():
        frame.to_csv(output_dir / filename, index=False)
    return outputs


def run(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    config_path = Path(args.config).resolve()
    config = load_json(config_path)
    verify_config_semantics(config)
    protected_hashes = verify_protected_configuration(config)
    implementation_hashes = {
        "experiments/run_cp6_unseen_ap_validation.py": sha256_file(Path(__file__)),
        "positioning/unseen_ap_validation.py": sha256_file(
            PROJECT_ROOT / "positioning" / "unseen_ap_validation.py"
        ),
    }
    signature = run_signature(
        config_path,
        protected_hashes,
        implementation_hashes,
    )
    frozen_positioning = load_json(PROTECTED_PATHS["outputs/cp1/frozen_positioning_config.json"])

    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists() and args.force:
        shutil.rmtree(output_dir)
    if output_dir.exists() and not args.resume:
        raise FileExistsError(
            f"Output exists; use --resume or an empty path: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    log("Loading training/validation data and verifying runtime geometry aggregation...")
    prepared = prepare_cp6_data(REFERENCE_REPO)
    reject_forbidden_input_paths(prepared.input_paths)
    inventory = scenario_ap_inventory(prepared)
    inventory = select_inventory(inventory, args.scenario, args.ap)
    seeds = config["training"]["seeds"]
    if args.seed is not None:
        if int(args.seed) not in seeds:
            raise ValueError(f"Diagnostic seed is not approved: {args.seed}")
        seeds = [int(args.seed)]
    diagnostic = args.scenario is not None or args.seed is not None
    log(
        f"Starting {'diagnostic' if diagnostic else 'full'} run: "
        f"{len(inventory)} APs x {len(seeds)} seeds x 2 modalities"
    )

    training_records: list[dict[str, Any]] = []
    residual_frames: list[pd.DataFrame] = []
    contribution_frames: list[pd.DataFrame] = []
    estimate_frames: list[pd.DataFrame] = []
    total_runs = len(inventory) * len(seeds)
    completed = 0
    for ap in inventory.itertuples(index=False):
        scenario = str(ap.scenario)
        ap_id = int(ap.AP_id_raw)
        for seed in seeds:
            completed += 1
            log(
                f"[{completed}/{total_runs}] {scenario}/AP{ap_id}, seed={seed}: "
                "RSS and RTT training"
            )
            residual_by_modality: dict[str, pd.DataFrame] = {}
            for modality in ["RSS", "RTT"]:
                record, residuals = train_or_load_modality_run(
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
                residual_frames.append(residuals)
                residual_by_modality[modality] = residuals
            metrics, estimates = save_or_load_positioning_run(
                prepared=prepared,
                frozen_positioning=frozen_positioning,
                output_dir=output_dir,
                signature=signature,
                scenario=scenario,
                ap_id=ap_id,
                seed=int(seed),
                rss_residuals=residual_by_modality["RSS"],
                rtt_residuals=residual_by_modality["RTT"],
                resume=args.resume,
            )
            contribution_frames.append(metrics)
            estimate_frames.append(estimates)

    tables = write_final_outputs(
        output_dir,
        training_records,
        residual_frames,
        contribution_frames,
        estimate_frames,
    )
    manifest = {
        "checkpoint": 6,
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
        "features": config["training"]["features"],
        "seeds": seeds,
        "n_scenario_scoped_APs": int(len(inventory)),
        "n_training_runs": int(len(training_records)),
        "official_test_artifacts_accessed": False,
        "saved_AP_Twin_predictions_accessed": False,
        "input_paths": [str(path) for path in prepared.input_paths],
        "output_rows": {name: int(len(frame)) for name, frame in tables.items()},
    }
    save_json(output_dir / "run_manifest.json", manifest)
    log(f"Complete in {manifest['elapsed_seconds']:.1f} seconds: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "config" / "cp6_unseen_ap_validation.json"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "outputs" / "cp6"),
    )
    parser.add_argument("--scenario", help="Diagnostic-only scenario filter")
    parser.add_argument("--ap", type=int, help="Diagnostic-only AP filter")
    parser.add_argument("--seed", type=int, help="Diagnostic-only seed filter")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse only compatible completed CP6 run shards",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Remove only the explicitly selected output directory before running",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
