# ============================================================
# experiments/run_cp8_relocation_validation_selection.py
# ------------------------------------------------------------
# Purpose:
# - Score the complete, previously frozen CP8 virtual candidate inventory.
# - Select a candidate only by frozen hybrid validation RMSE relative to the
#   model-consistent twin-origin control.
#
# Scientific protocol:
# - Read the immutable protocol/inventory/control freeze before scoring.
# - Use all five CP8A model repetitions and the fixed observed-link domain.
# - Never shrink the frozen RP population after a candidate outcome.
# - Do not access official test, retrain, resample residuals, or add criteria.
# ============================================================

"""Run CP8 validation-side, model-consistent single-AP relocation selection."""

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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_REPO = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.freeze_cp8_relocation_validation_protocol import (  # noqa: E402
    CONFIG_PATH,
    OUTPUT_DIR,
    PROTECTED_PATHS,
    load_json,
    normalize_boolean,
    save_json,
    sha256_file,
    verify_config,
    verify_no_forbidden_path,
    verify_protected_files,
)
from planning.relocation_validation_selection import (  # noqa: E402
    aggregate_candidate_repetitions,
    evaluate_on_frozen_population,
    freeze_validation_decisions,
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


def log(message: str) -> None:
    print(f"[cp8_relocation_selection] {message}", flush=True)


def scoring_signature(
    freeze_manifest: dict[str, Any],
    implementation_hashes: dict[str, str],
) -> str:
    payload = {
        "freeze_manifest_sha256": sha256_file(
            OUTPUT_DIR / "selection_input_freeze_manifest.json"
        ),
        "frozen_files_sha256": freeze_manifest["frozen_files_sha256"],
        "implementation_sha256": implementation_hashes,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def verify_input_freeze(
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    protected_hashes = verify_protected_files(config)
    manifest_path = OUTPUT_DIR / "selection_input_freeze_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = load_json(manifest_path)
    if manifest.get("status") != "frozen_ready_for_candidate_scoring":
        raise RuntimeError("CP8 candidate-independent controls are not frozen")
    if manifest.get("candidate_performance_computed") is not False:
        raise RuntimeError("Freeze manifest unexpectedly contains candidate outcomes")
    if manifest.get("official_test_artifacts_accessed") is not False:
        raise RuntimeError("Freeze manifest does not attest official-test exclusion")
    for filename, expected in manifest["frozen_files_sha256"].items():
        path = OUTPUT_DIR / filename
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"Frozen CP8 selection input changed: {filename}")
    protocol_freeze = OUTPUT_DIR / "protocol_freeze_manifest.json"
    if sha256_file(protocol_freeze) != manifest["protocol_freeze_manifest_sha256"]:
        raise RuntimeError("Protocol/candidate inventory freeze manifest changed")
    if manifest["frozen_files_sha256"]["frozen_protocol.json"] != sha256_file(
        OUTPUT_DIR / "frozen_protocol.json"
    ):
        raise RuntimeError("Frozen protocol changed")
    return manifest, protected_hashes


def select_diagnostic_inventory(
    inventory: pd.DataFrame,
    scenario: str | None,
    candidate_id: str | None,
) -> pd.DataFrame:
    if scenario is None and candidate_id is None:
        return inventory
    if scenario is None or candidate_id is None:
        raise ValueError("Diagnostic run requires --scenario and --candidate-id")
    selected = inventory.loc[
        (inventory["scenario"] == scenario)
        & (inventory["candidate_id"] == candidate_id)
    ].reset_index(drop=True)
    if len(selected) != 1:
        raise ValueError(f"Unknown frozen candidate: {scenario}/{candidate_id}")
    authorized = normalize_boolean(
        selected["candidate_evaluation_authorized"]
    )
    if not bool(authorized.iloc[0]):
        raise ValueError("Diagnostic candidate belongs to unavailable AP selection")
    return selected


def link_domain_keys(
    frozen_domains: pd.DataFrame,
    scenario: str,
    domain: str,
) -> set[tuple[str, str, int]]:
    selected = frozen_domains.loc[
        (frozen_domains["scenario"] == scenario)
        & (frozen_domains["link_domain"] == domain)
    ]
    return observed_link_keys(selected)


def candidate_shard_paths(
    output_dir: Path,
    candidate_id: str,
) -> dict[str, Path]:
    shard_dir = output_dir / "candidate_shards"
    return {
        "metrics": shard_dir / f"{candidate_id}_metrics.csv",
        "failures": shard_dir / f"{candidate_id}_failures.csv",
        "metadata": shard_dir / f"{candidate_id}_metadata.json",
    }


def score_candidate_or_load(
    *,
    candidate: pd.Series,
    prepared,
    config: dict[str, Any],
    frozen: dict[str, Any],
    model_inventory: pd.DataFrame,
    frozen_domains: pd.DataFrame,
    frozen_population: pd.DataFrame,
    walls_by_scenario: dict,
    rss_reference_features: pd.DataFrame,
    rss_query_features: pd.DataFrame,
    seeds: list[int],
    output_dir: Path,
    signature: str,
    resume: bool,
    booster_cache: dict[tuple[str, int, int, str], Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scenario = str(candidate["scenario"])
    candidate_id = str(candidate["candidate_id"])
    ap_id = int(candidate["selected_AP_id"])
    paths = candidate_shard_paths(output_dir, candidate_id)
    if resume and all(path.is_file() for path in paths.values()):
        metadata = load_json(paths["metadata"])
        if metadata.get("scoring_signature") != signature:
            raise RuntimeError(f"Incompatible candidate shard: {candidate_id}")
        return pd.read_csv(paths["metrics"]), pd.read_csv(paths["failures"])

    scenario_rps = prepared.val_rps.loc[
        prepared.val_rps["scenario"] == scenario
    ].reset_index(drop=True)
    frozen_rp_keys = set(
        frozen_population.loc[
            (frozen_population["scenario"] == scenario)
            & normalize_boolean(
                frozen_population["included_in_frozen_population"]
            ),
            "rp_key",
        ].astype(str)
    )
    if not frozen_rp_keys:
        raise RuntimeError(f"No frozen comparison population for {scenario}")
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
        reference_all["AP_id_raw"].astype(int) == ap_id
    ].reset_index(drop=True)
    rss_query_heldout = rss_query_all.loc[
        rss_query_all["AP_id_raw"].astype(int) == ap_id
    ].reset_index(drop=True)
    rtt_query_heldout = rtt_query_all.loc[
        rtt_query_all["AP_id_raw"].astype(int) == ap_id
    ].reset_index(drop=True)
    metrics_rows: list[dict[str, Any]] = []
    failure_frames: list[pd.DataFrame] = []
    try:
        relocated_reference = relocate_observed_links(
            reference_heldout,
            candidate_x_grid=float(candidate["candidate_x_grid"]),
            candidate_y_grid=float(candidate["candidate_y_grid"]),
            walls_by_scenario=walls_by_scenario,
        )
        relocated_rss_query = relocate_observed_links(
            rss_query_heldout,
            candidate_x_grid=float(candidate["candidate_x_grid"]),
            candidate_y_grid=float(candidate["candidate_y_grid"]),
            walls_by_scenario=walls_by_scenario,
        )
        relocated_rtt_query = relocate_observed_links(
            rtt_query_heldout,
            candidate_x_grid=float(candidate["candidate_x_grid"]),
            candidate_y_grid=float(candidate["candidate_y_grid"]),
            walls_by_scenario=walls_by_scenario,
        )
    except (KeyError, ValueError, RuntimeError) as error:
        for seed in seeds:
            metrics_rows.append(
                {
                    "scenario": scenario,
                    "candidate_id": candidate_id,
                    "selected_AP_id": ap_id,
                    "seed": int(seed),
                    "candidate_x_grid": float(candidate["candidate_x_grid"]),
                    "candidate_y_grid": float(candidate["candidate_y_grid"]),
                    "candidate_x_m": float(candidate["candidate_x_m"]),
                    "candidate_y_m": float(candidate["candidate_y_m"]),
                    "n_frozen_population_RPs": int(len(frozen_rp_keys)),
                    "n_successful_RPs": 0,
                    "n_failed_RPs": np.nan,
                    "RMSE_m": np.nan,
                    "n_reference_RSS_predictions": 0,
                    "n_query_RSS_predictions": 0,
                    "n_query_RTT_predictions": 0,
                    "n_reference_RSS_positioning_unusable": 0,
                    "n_query_RSS_positioning_unusable": 0,
                    "n_query_RTT_sentinel_unusable": 0,
                    "n_query_RTT_nonpositive": 0,
                    "structural_link_domains_match": False,
                    "status": "unavailable_feature_generation",
                    "unavailable_reason": str(error),
                }
            )
        return pd.DataFrame(metrics_rows), pd.DataFrame()

    features = config["models"]["features"]
    for seed in seeds:
        records = model_inventory.loc[
            (model_inventory["scenario"] == scenario)
            & (model_inventory["heldout_AP_id"].astype(int) == ap_id)
            & (model_inventory["seed"].astype(int) == int(seed))
        ]
        boosters = {}
        for modality in ["RSS", "RTT"]:
            record = records.loc[records["modality"] == modality]
            if len(record) != 1:
                raise RuntimeError("Frozen selected-model inventory is incomplete")
            row = record.iloc[0]
            cache_key = (scenario, ap_id, int(seed), modality)
            if cache_key not in booster_cache:
                booster_cache[cache_key] = load_best_booster(
                    PROJECT_ROOT / str(row["best_model_path"]),
                    expected_rounds=int(row["best_iteration"]) + 1,
                )
            boosters[modality] = booster_cache[cache_key]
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
        domain_match = (
            observed_link_keys(ref_structural)
            == link_domain_keys(frozen_domains, scenario, "reference_RSS")
            and observed_link_keys(rss_structural)
            == link_domain_keys(frozen_domains, scenario, "validation_query_RSS")
            and observed_link_keys(rtt_structural)
            == link_domain_keys(frozen_domains, scenario, "validation_query_RTT")
        )
        if not domain_match:
            raise RuntimeError("Candidate structural domain differs from frozen links")
        conditions, source_audit = build_positioning_conditions(
            reference_all,
            rss_query_all,
            rtt_query_all,
            twin_reference,
            twin_rss,
            twin_rtt,
            ap_id=ap_id,
        )
        if source_audit["n_C_measured_heldout_values"] != 0:
            raise RuntimeError("Candidate condition C contains measured held-out values")
        reference_c, rss_c, rtt_c = conditions["C_twin"]
        estimates = run_frozen_positioning_branches(
            reference_c,
            rss_c,
            rtt_c,
            scenario_rps,
            frozen,
        )["HYBRID"]
        metrics, _, failures = evaluate_on_frozen_population(
            estimates,
            frozen_rp_keys,
        )
        metrics_rows.append(
            {
                "scenario": scenario,
                "candidate_id": candidate_id,
                "selected_AP_id": ap_id,
                "seed": int(seed),
                "candidate_x_grid": float(candidate["candidate_x_grid"]),
                "candidate_y_grid": float(candidate["candidate_y_grid"]),
                "candidate_x_m": float(candidate["candidate_x_m"]),
                "candidate_y_m": float(candidate["candidate_y_m"]),
                **metrics,
                "n_reference_RSS_predictions": int(len(ref_structural)),
                "n_query_RSS_predictions": int(len(rss_structural)),
                "n_query_RTT_predictions": int(len(rtt_structural)),
                "n_reference_RSS_positioning_unusable": int(
                    (~ref_structural["positioning_usable"].astype(bool)).sum()
                ),
                "n_query_RSS_positioning_unusable": int(
                    (~rss_structural["positioning_usable"].astype(bool)).sum()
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
                "structural_link_domains_match": domain_match,
                "unavailable_reason": "",
            }
        )
        if not failures.empty:
            failures = failures.copy()
            failures.insert(0, "seed", int(seed))
            failures.insert(0, "selected_AP_id", ap_id)
            failures.insert(0, "candidate_id", candidate_id)
            failures.insert(0, "candidate_scenario", scenario)
            failure_frames.append(failures)

    metrics_frame = pd.DataFrame(metrics_rows)
    failure_frame = (
        pd.concat(failure_frames, ignore_index=True)
        if failure_frames
        else pd.DataFrame(
            columns=[
                "candidate_scenario",
                "candidate_id",
                "selected_AP_id",
                "seed",
                "scenario",
                "rp_key",
                "failure_reason",
            ]
        )
    )
    paths["metrics"].parent.mkdir(parents=True, exist_ok=True)
    metrics_frame.to_csv(paths["metrics"], index=False)
    failure_frame.to_csv(paths["failures"], index=False)
    save_json(
        paths["metadata"],
        {
            "scoring_signature": signature,
            "scenario": scenario,
            "candidate_id": candidate_id,
            "selected_AP_id": ap_id,
            "seeds": seeds,
            "candidate_feature_generation": "complete",
            "official_test_artifacts_accessed": False,
        },
    )
    return metrics_frame, failure_frame


def main(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    config = load_json(CONFIG_PATH)
    frozen = load_json(PROTECTED_PATHS["outputs/cp1/frozen_positioning_config.json"])
    verify_config(config, frozen)
    freeze_manifest, protected_hashes = verify_input_freeze(config)
    implementation_hashes = {
        "experiments/run_cp8_relocation_validation_selection.py": sha256_file(
            Path(__file__)
        ),
        "planning/relocation_validation_selection.py": sha256_file(
            PROJECT_ROOT / "planning" / "relocation_validation_selection.py"
        ),
        "positioning/relocation_compatible_validation.py": sha256_file(
            PROJECT_ROOT / "positioning" / "relocation_compatible_validation.py"
        ),
    }
    signature = scoring_signature(freeze_manifest, implementation_hashes)
    diagnostic = args.scenario is not None or args.seed is not None
    worker_requested = args.worker_index is not None or args.worker_count is not None
    if worker_requested:
        if args.worker_index is None or args.worker_count is None:
            raise ValueError("Parallel shards require --worker-index and --worker-count")
        if not args.shard_only:
            raise ValueError("Parallel workers must use --shard-only")
        if diagnostic:
            raise ValueError("Diagnostic and parallel-worker modes cannot be combined")
        if args.worker_count < 1 or not 0 <= args.worker_index < args.worker_count:
            raise ValueError("Invalid parallel-worker index/count")
    elif args.shard_only:
        raise ValueError("--shard-only is reserved for indexed parallel workers")
    output_dir = (
        Path(args.diagnostic_output_dir).resolve() if diagnostic else OUTPUT_DIR
    )
    if diagnostic:
        if output_dir.exists():
            raise FileExistsError(f"Diagnostic output exists: {output_dir}")
        output_dir.mkdir(parents=True)
    elif (OUTPUT_DIR / "validation_decisions.csv").exists() and not args.resume:
        raise FileExistsError("Complete candidate outputs already exist")

    log("Loading immutable validation-side selection inputs...")
    prepared = prepare_cp6_data(REFERENCE_REPO)
    for path in prepared.input_paths:
        verify_no_forbidden_path(path)
    inventory = pd.read_csv(OUTPUT_DIR / "frozen_candidate_inventory.csv")
    authorized_flags = normalize_boolean(
        inventory["candidate_evaluation_authorized"]
    )
    authorized = inventory.loc[authorized_flags].reset_index(drop=True)
    authorized = select_diagnostic_inventory(
        authorized,
        args.scenario,
        args.candidate_id,
    )
    if worker_requested:
        partitions = np.array_split(np.arange(len(authorized)), args.worker_count)
        authorized = authorized.iloc[partitions[args.worker_index]].reset_index(drop=True)
    seeds = list(config["models"]["seeds"])
    if args.seed is not None:
        if int(args.seed) not in seeds:
            raise ValueError(f"Diagnostic seed is not frozen: {args.seed}")
        seeds = [int(args.seed)]
    model_inventory = pd.read_csv(OUTPUT_DIR / "frozen_model_inventory.csv")
    frozen_domains = pd.read_csv(OUTPUT_DIR / "frozen_observed_link_domains.csv")
    frozen_population = pd.read_csv(
        OUTPUT_DIR / "frozen_comparison_population.csv"
    )
    frozen_population["included_in_frozen_population"] = normalize_boolean(
        frozen_population["included_in_frozen_population"]
    )
    walls = load_wall_geometries(PROTECTED_PATHS["reference_vector_floorplans.json"])
    rss_reference_features = attach_model_features(
        prepared.rss_train,
        prepared.xgb_train_joint_geometry,
        config["models"]["features"],
    )
    rss_query_features = attach_model_features(
        prepared.rss_val,
        prepared.xgb_val_joint_geometry,
        config["models"]["features"],
    )
    log(
        f"Scoring {'diagnostic' if diagnostic else 'complete frozen'} inventory: "
        f"{len(authorized)} candidates x {len(seeds)} seeds"
    )

    metric_frames: list[pd.DataFrame] = []
    failure_frames: list[pd.DataFrame] = []
    booster_cache: dict[tuple[str, int, int, str], Any] = {}
    total = len(authorized)
    for index, candidate in authorized.iterrows():
        completed = index + 1
        if completed == 1 or completed % 20 == 0 or completed == total:
            log(
                f"[{completed}/{total}] {candidate['scenario']}/"
                f"{candidate['candidate_id']}"
            )
        metrics, failures = score_candidate_or_load(
            candidate=candidate,
            prepared=prepared,
            config=config,
            frozen=frozen,
            model_inventory=model_inventory,
            frozen_domains=frozen_domains,
            frozen_population=frozen_population,
            walls_by_scenario=walls,
            rss_reference_features=rss_reference_features,
            rss_query_features=rss_query_features,
            seeds=seeds,
            output_dir=output_dir,
            signature=signature,
            resume=args.resume,
            booster_cache=booster_cache,
        )
        metric_frames.append(metrics)
        if not failures.empty:
            failure_frames.append(failures)
    per_seed = pd.concat(metric_frames, ignore_index=True).sort_values(
        ["scenario", "candidate_id", "seed"]
    )
    failures = (
        pd.concat(failure_frames, ignore_index=True)
        if failure_frames
        else pd.DataFrame(
            columns=[
                "candidate_scenario",
                "candidate_id",
                "selected_AP_id",
                "seed",
                "scenario",
                "rp_key",
                "failure_reason",
            ]
        )
    )
    if diagnostic:
        per_seed.to_csv(output_dir / "diagnostic_candidate_metrics.csv", index=False)
        failures.to_csv(output_dir / "diagnostic_candidate_failures.csv", index=False)
        save_json(
            output_dir / "diagnostic_manifest.json",
            {
                "status": "diagnostic_only_not_scientific",
                "scoring_signature": signature,
                "scenario": args.scenario,
                "candidate_id": args.candidate_id,
                "seeds": seeds,
                "elapsed_seconds": float(time.perf_counter() - started),
                "official_test_artifacts_accessed": False,
                "candidate_selection_performed": False,
            },
        )
        log("Diagnostic complete; no validation decision was computed")
        return
    if worker_requested:
        worker_manifest_path = OUTPUT_DIR / f"shard_worker_{args.worker_index}.json"
        save_json(
            worker_manifest_path,
            {
                "status": "candidate_shards_complete_no_selection_performed",
                "command": " ".join(sys.argv),
                "worker_index": int(args.worker_index),
                "worker_count": int(args.worker_count),
                "n_candidates": int(len(authorized)),
                "n_candidate_seed_runs": int(len(per_seed)),
                "n_candidate_failures": int(len(failures)),
                "scoring_signature": signature,
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": float(time.perf_counter() - started),
                "candidate_selection_performed": False,
                "official_test_artifacts_accessed": False,
            },
        )
        log("Worker shard complete; no validation decision was computed")
        return

    summary = aggregate_candidate_repetitions(per_seed)
    controls = pd.read_csv(OUTPUT_DIR / "control_metrics_summary.csv")
    decisions = freeze_validation_decisions(
        summary,
        controls,
        config["AP_selection"],
    )
    tables = {
        "candidate_metrics_per_seed.csv": per_seed,
        "candidate_metrics_multiseed.csv": summary,
        "candidate_failure_records.csv": failures,
        "validation_decisions.csv": decisions,
    }
    for filename, frame in tables.items():
        frame.to_csv(OUTPUT_DIR / filename, index=False)
    decision_payload = {
        "checkpoint": "8_validation_selection",
        "stage": "validation_side_single_AP_relocation_selection",
        "status": "complete",
        "selection_rule": config["selection"],
        "candidate_inventory_sha256": sha256_file(
            OUTPUT_DIR / "frozen_candidate_inventory.csv"
        ),
        "frozen_population_sha256": sha256_file(
            OUTPUT_DIR / "frozen_comparison_population.csv"
        ),
        "model_inventory_sha256": sha256_file(
            OUTPUT_DIR / "frozen_model_inventory.csv"
        ),
        "decisions": decisions.replace({np.nan: None}).to_dict(orient="records"),
        "decision_frozen_utc": datetime.now(timezone.utc).isoformat(),
        "official_test_artifacts_accessed": False,
        "robustness_or_uncertainty_performed": False,
    }
    save_json(OUTPUT_DIR / "frozen_validation_decisions.json", decision_payload)
    manifest = {
        "checkpoint": "8_validation_selection",
        "experiment": config["experiment"],
        "status": "complete",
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
        "scoring_signature": signature,
        "selection_input_freeze_manifest_sha256": sha256_file(
            OUTPUT_DIR / "selection_input_freeze_manifest.json"
        ),
        "protected_sha256": protected_hashes,
        "implementation_sha256": implementation_hashes,
        "n_candidates_frozen_total": int(len(inventory)),
        "n_candidates_scored": int(len(summary)),
        "n_candidate_seed_runs": int(len(per_seed)),
        "n_candidate_failures": int(len(failures)),
        "n_models_trained": 0,
        "official_test_artifacts_accessed": False,
        "saved_official_test_predictions_accessed": False,
        "robustness_or_uncertainty_performed": False,
        "candidate_subsampling_performed": False,
        "output_rows": {name: int(len(frame)) for name, frame in tables.items()},
        "output_sha256": {
            **{
                name: sha256_file(OUTPUT_DIR / name) for name in tables
            },
            "frozen_validation_decisions.json": sha256_file(
                OUTPUT_DIR / "frozen_validation_decisions.json"
            ),
        },
        "parallel_shard_execution_manifests": {
            path.name: sha256_file(path)
            for path in sorted(OUTPUT_DIR.glob("shard_worker_*.json"))
        },
    }
    save_json(OUTPUT_DIR / "run_manifest.json", manifest)
    log(f"Complete in {manifest['elapsed_seconds']:.1f} seconds: {OUTPUT_DIR}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", help="Diagnostic-only scenario")
    parser.add_argument("--candidate-id", help="Diagnostic-only frozen candidate")
    parser.add_argument("--seed", type=int, help="Diagnostic-only fixed seed")
    parser.add_argument(
        "--diagnostic-output-dir",
        default=str(PROJECT_ROOT / "tmp" / "cp8_relocation_smoke"),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse only signature-compatible candidate shards",
    )
    parser.add_argument("--worker-index", type=int)
    parser.add_argument("--worker-count", type=int)
    parser.add_argument(
        "--shard-only",
        action="store_true",
        help="Score one deterministic worker partition without selecting",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
