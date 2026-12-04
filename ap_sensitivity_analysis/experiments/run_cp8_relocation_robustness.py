# ============================================================
# experiments/run_cp8_relocation_robustness.py
# ------------------------------------------------------------
# Purpose:
# - Propagate frozen CP8A empirical residuals through frozen CP8 relocations.
# - Report fixed-repetition robustness relative to measured original layouts.
#
# Scientific protocol:
# - Execute exactly 9,604 repetitions per scenario and fixed model seed.
# - Never adapt repetitions, shrink the RP population, or penalize failures.
# - Keep twin origin as a fixed model-bias reference, never as the baseline.
# ============================================================

"""Run the fixed CP8 relocation robustness experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_REPO = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.freeze_cp8_relocation_robustness_protocol import (  # noqa: E402
    CONFIG_PATH,
    OUTPUT_DIR,
    SELECTION_DIR,
    load_json,
    protected_path,
    save_json,
    sha256_file,
    verify_no_forbidden_path,
)
from planning.relocation_robustness import (  # noqa: E402
    RSS_SENTINEL_DBM,
    RTT_SENTINEL_M,
    build_fast_rss_state,
    build_rtt_lookup,
    cell_rngs,
    estimate_rss_batch,
    fuse_hybrid_batch,
    rtt_estimates_from_draws,
    summarize_seed_repetitions,
)
from positioning.relocation_compatible_validation import (  # noqa: E402
    MODEL_SOURCE,
    build_positioning_conditions,
)
from positioning.unseen_ap_validation import (  # noqa: E402
    prepare_cp6_data,
    run_frozen_positioning_branches,
)


BATCH_SIZE = 64


def log(message: str) -> None:
    print(f"[cp8_robustness] {message}", flush=True)


def verify_freeze(config: dict[str, Any]) -> dict[str, Any]:
    manifest_path = OUTPUT_DIR / "input_freeze_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Run the CP8 robustness input freeze first")
    manifest = load_json(manifest_path)
    if manifest.get("status") != "frozen_ready_for_fixed_robustness_execution":
        raise RuntimeError("CP8 robustness input freeze is not ready")
    if manifest.get("robustness_outcomes_computed") is not False:
        raise RuntimeError("Input freeze unexpectedly contains robustness outcomes")
    if manifest.get("random_draws_performed") is not False:
        raise RuntimeError("Input freeze unexpectedly performed random draws")
    if manifest.get("official_test_artifacts_accessed") is not False:
        raise RuntimeError("Input freeze does not attest official-test exclusion")
    if sha256_file(CONFIG_PATH) != manifest["config_sha256"]:
        raise RuntimeError("Frozen CP8 robustness configuration changed")
    for label, expected in manifest["protected_sha256"].items():
        if sha256_file(protected_path(label)) != expected:
            raise RuntimeError(f"Protected robustness input changed: {label}")
    for filename, expected in manifest["frozen_files_sha256"].items():
        if sha256_file(OUTPUT_DIR / filename) != expected:
            raise RuntimeError(f"Frozen robustness table changed: {filename}")
    if int(manifest["fixed_repetitions_per_scenario_and_seed"]) != 9604:
        raise RuntimeError("Frozen repetition count changed")
    return manifest


def normalized_boolean(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    normalized = series.astype(str).str.strip().str.lower()
    if not set(normalized.unique()).issubset({"true", "false"}):
        raise RuntimeError("Unexpected archived boolean value")
    return normalized.map({"true": True, "false": False}).astype(bool)


def structural_to_positioning_frame(
    structural: pd.DataFrame,
    values: np.ndarray,
    *,
    modality: str,
) -> pd.DataFrame:
    """Apply CP0 validity to one perturbed target-free structural link frame."""
    modality = str(modality).upper()
    values = np.asarray(values, dtype=float)
    if len(values) != len(structural):
        raise ValueError("Perturbed value count differs from structural link domain")
    if modality == "RSS":
        target = "RSS_dBm"
        valid = np.isfinite(values) & (values > RSS_SENTINEL_DBM)
        source = "RSS_source"
    elif modality == "RTT":
        target = "RTT_m"
        valid = np.isfinite(values) & (values < RTT_SENTINEL_M)
        source = "RTT_source"
    else:
        raise ValueError(f"Unsupported modality: {modality}")
    frame = structural.loc[valid].copy().reset_index(drop=True)
    frame[target] = values[valid]
    frame[source] = MODEL_SOURCE
    if modality == "RTT":
        frame["RTT_solver_valid"] = np.isfinite(frame[target]) & (
            frame[target] > 0.0
        )
    return frame


def restore_measured_rp_coordinates(
    structural: pd.DataFrame,
    measured_links: pd.DataFrame,
) -> pd.DataFrame:
    """Remove harmless CSV float roundoff from a reloaded structural identity."""
    coordinates = measured_links[
        ["scenario", "rp_key", "AP_id_raw", "RX_x", "RX_y", "RP_x_m", "RP_y_m"]
    ].drop_duplicates(["scenario", "rp_key", "AP_id_raw"])
    restored = structural.drop(
        columns=["RX_x", "RX_y", "RP_x_m", "RP_y_m"],
    ).merge(
        coordinates,
        on=["scenario", "rp_key", "AP_id_raw"],
        how="left",
        validate="one_to_one",
    )
    if restored[["RX_x", "RX_y", "RP_x_m", "RP_y_m"]].isna().any().any():
        raise RuntimeError("Structural link cannot restore its measured RP identity")
    return restored.sort_values("rp_key", kind="stable").reset_index(drop=True)


def first_draws(
    config: dict[str, Any],
    *,
    scenario_index: int,
    seed_index: int,
    n_reference_links: int,
    n_query_links: int,
    n_reference_pool: int,
    n_query_pool: int,
) -> tuple[np.ndarray, np.ndarray]:
    reference_rng, query_rng = cell_rngs(
        base_entropy=int(
            config["random_number_generation"][
                "base_entropy_first_128_sha256_bits_big_endian"
            ]
        ),
        scenario_index=scenario_index,
        model_seed_index=seed_index,
    )
    return (
        reference_rng.integers(0, n_reference_pool, size=(1, n_reference_links)),
        query_rng.integers(0, n_query_pool, size=(1, n_query_links)),
    )


def verify_fast_path_exactly(
    *,
    config: dict[str, Any],
    frozen_positioning: dict[str, Any],
    scenario_index: int,
    seed_index: int,
    reference_all: pd.DataFrame,
    rss_query_all: pd.DataFrame,
    rtt_query_all: pd.DataFrame,
    frozen_rps: pd.DataFrame,
    ap_id: int,
    reference_structural: pd.DataFrame,
    rss_structural: pd.DataFrame,
    rtt_structural: pd.DataFrame,
    reference_pool: np.ndarray,
    query_rss_pool: np.ndarray,
    query_rtt_pool: np.ndarray,
    rss_state,
    rtt_lookup,
) -> float:
    """Compare the first frozen RNG draw with the original positioning code."""
    reference_structural = restore_measured_rp_coordinates(
        reference_structural,
        reference_all.loc[reference_all["AP_id_raw"].astype(int) == int(ap_id)],
    )
    rss_structural = restore_measured_rp_coordinates(
        rss_structural,
        rss_query_all.loc[rss_query_all["AP_id_raw"].astype(int) == int(ap_id)],
    )
    rtt_structural = restore_measured_rp_coordinates(
        rtt_structural,
        rtt_query_all.loc[rtt_query_all["AP_id_raw"].astype(int) == int(ap_id)],
    )
    reference_indices, query_indices = first_draws(
        config,
        scenario_index=scenario_index,
        seed_index=seed_index,
        n_reference_links=len(reference_structural),
        n_query_links=len(rss_structural),
        n_reference_pool=len(reference_pool),
        n_query_pool=len(query_rss_pool),
    )
    reference_draws = reference_pool[reference_indices]
    query_rss_draws = query_rss_pool[query_indices]
    fast_rss, fast_rss_success = estimate_rss_batch(
        rss_state,
        reference_draws,
        query_rss_draws,
    )
    fast_rtt, fast_rtt_success, _ = rtt_estimates_from_draws(
        rtt_lookup,
        query_indices,
    )
    fast_hybrid, fast_success = fuse_hybrid_batch(
        fast_rss,
        fast_rss_success,
        fast_rtt,
        fast_rtt_success,
        alpha_rss=float(frozen_positioning["hybrid"]["alpha_RSS"]),
    )

    reference_values = (
        reference_structural["predicted_value"].to_numpy(dtype=float)
        + reference_draws[0]
    )
    rss_values = (
        rss_structural["predicted_value"].to_numpy(dtype=float)
        + query_rss_draws[0]
    )
    rtt_values = (
        rtt_structural["predicted_value"].to_numpy(dtype=float)
        + query_rtt_pool[query_indices[0]]
    )
    twin_reference = structural_to_positioning_frame(
        reference_structural,
        reference_values,
        modality="RSS",
    )
    twin_rss = structural_to_positioning_frame(
        rss_structural,
        rss_values,
        modality="RSS",
    )
    twin_rtt = structural_to_positioning_frame(
        rtt_structural,
        rtt_values,
        modality="RTT",
    )
    conditions, audit = build_positioning_conditions(
        reference_all,
        rss_query_all,
        rtt_query_all,
        twin_reference,
        twin_rss,
        twin_rtt,
        ap_id=int(ap_id),
    )
    if audit["n_C_measured_heldout_values"] != 0:
        raise RuntimeError("Exact smoke condition C contains measured held-out value")
    reference_c, rss_c, rtt_c = conditions["C_twin"]
    exact = run_frozen_positioning_branches(
        reference_c,
        rss_c,
        rtt_c,
        frozen_rps,
        frozen_positioning,
    )["HYBRID"].sort_values("rp_key", kind="stable").reset_index(drop=True)
    exact_success = exact["success"].astype(bool).to_numpy()
    if not np.array_equal(exact_success, fast_success[0]):
        raise RuntimeError("Fast robustness path changes frozen hybrid success")
    successful = exact_success
    differences = np.abs(
        exact.loc[successful, ["estimate_x_m", "estimate_y_m"]].to_numpy(dtype=float)
        - fast_hybrid[0, successful]
    )
    maximum = float(differences.max()) if differences.size else 0.0
    if maximum > 1e-9:
        raise RuntimeError(f"Fast robustness path differs from frozen code by {maximum} m")
    return maximum


def simulate_cell(
    *,
    config: dict[str, Any],
    frozen_positioning: dict[str, Any],
    scenario: str,
    seed: int,
    scenario_index: int,
    seed_index: int,
    repetitions: int,
    rss_state,
    rtt_lookup,
    reference_pool: np.ndarray,
    query_rss_pool: np.ndarray,
    measured_baseline_rmse: float,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Execute one non-adaptive fixed scenario/model-seed simulation cell."""
    reference_rng, query_rng = cell_rngs(
        base_entropy=int(
            config["random_number_generation"][
                "base_entropy_first_128_sha256_bits_big_endian"
            ]
        ),
        scenario_index=scenario_index,
        model_seed_index=seed_index,
    )
    alpha = float(frozen_positioning["hybrid"]["alpha_RSS"])
    rows: list[dict[str, Any]] = []
    failure_counts = np.zeros(len(rss_state.query_rp_keys), dtype=np.int64)
    completed = 0
    while completed < int(repetitions):
        batch = min(BATCH_SIZE, int(repetitions) - completed)
        reference_indices = reference_rng.integers(
            0,
            len(reference_pool),
            size=(batch, len(rss_state.reference_base_prediction)),
        )
        query_indices = query_rng.integers(
            0,
            len(query_rss_pool),
            size=(batch, len(rss_state.query_base_prediction)),
        )
        rss_estimates, rss_success = estimate_rss_batch(
            rss_state,
            reference_pool[reference_indices],
            query_rss_pool[query_indices],
        )
        rtt_estimates, rtt_success, _ = rtt_estimates_from_draws(
            rtt_lookup,
            query_indices,
        )
        hybrid, success = fuse_hybrid_batch(
            rss_estimates,
            rss_success,
            rtt_estimates,
            rtt_success,
            alpha_rss=alpha,
        )
        failure_counts += (~success).sum(axis=0)
        errors = np.linalg.norm(
            hybrid - rss_state.truth_positions_m[None, :, :],
            axis=2,
        )
        complete = success.all(axis=1)
        rmse = np.full(batch, np.nan, dtype=float)
        if complete.any():
            rmse[complete] = np.sqrt(np.mean(errors[complete] ** 2, axis=1))
        delta = rmse - float(measured_baseline_rmse)
        primary = complete & (rmse < float(measured_baseline_rmse))
        for offset in range(batch):
            rows.append(
                {
                    "scenario": str(scenario),
                    "seed": int(seed),
                    "repetition": int(completed + offset),
                    "n_frozen_population_RPs": int(len(rss_state.query_rp_keys)),
                    "n_successful_RPs": int(success[offset].sum()),
                    "n_failed_RPs": int((~success[offset]).sum()),
                    "complete_population_success": bool(complete[offset]),
                    "relocated_RMSE_m": float(rmse[offset]),
                    "measured_original_layout_RMSE_m": float(measured_baseline_rmse),
                    "delta_RMSE_m": float(delta[offset]),
                    "complete_success_and_improved": bool(primary[offset]),
                }
            )
        completed += batch
    return pd.DataFrame(rows), failure_counts


def multiseed_summary(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Apply the established mean/sample-SD convention to seed-level results."""
    metrics = [
        "primary_robustness_frequency",
        "positioning_failure_frequency",
        "complete_population_success_frequency",
        "delta_RMSE_m_mean",
        "delta_RMSE_m_median",
        "delta_RMSE_m_P2_5",
        "delta_RMSE_m_P97_5",
    ]
    rows: list[dict[str, Any]] = []
    for scenario, group in per_seed.groupby("scenario", sort=True):
        if sorted(group["seed"].astype(int)) != [11, 22, 33, 44, 55]:
            raise RuntimeError(f"Fixed seed results are incomplete: {scenario}")
        row: dict[str, Any] = {
            "scenario": str(scenario),
            "n_fixed_model_seeds": 5,
            "model_seed_interpretation": (
                "model_repetitions_not_independent_measurement_error_samples"
            ),
        }
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            row[f"{metric}_mean_across_seeds"] = (
                float(np.mean(finite)) if len(finite) else np.nan
            )
            row[f"{metric}_sample_std_across_seeds"] = (
                float(np.std(finite, ddof=1)) if len(finite) > 1 else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def main(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    config = load_json(CONFIG_PATH)
    freeze_manifest = verify_freeze(config)
    frozen_positioning = load_json(
        PROJECT_ROOT / "outputs" / "cp1" / "frozen_positioning_config.json"
    )
    prepared = prepare_cp6_data(REFERENCE_REPO)
    for path in prepared.input_paths:
        verify_no_forbidden_path(path)

    frozen_population = pd.read_csv(
        SELECTION_DIR / "frozen_comparison_population.csv"
    )
    frozen_population["included_in_frozen_population"] = normalized_boolean(
        frozen_population["included_in_frozen_population"]
    )
    relocated_predictions = pd.read_csv(
        OUTPUT_DIR / "frozen_relocated_predictions.csv"
    )
    reference_pools = pd.read_csv(
        OUTPUT_DIR / "frozen_reference_rss_residual_pool.csv"
    )
    query_pools = pd.read_csv(OUTPUT_DIR / "frozen_query_paired_residual_pool.csv")
    controls = pd.read_csv(SELECTION_DIR / "control_metrics_per_repetition.csv")
    unperturbed = pd.read_csv(OUTPUT_DIR / "unperturbed_reconstruction_audit.csv")
    scenarios = config["random_number_generation"]["scenario_order"]
    seeds = config["random_number_generation"]["model_seed_order"]
    repetitions = int(config["precision"]["fixed_repetitions_per_scenario_and_seed"])
    diagnostic = args.diagnostic_scenario is not None or args.diagnostic_seed is not None
    if diagnostic:
        if args.diagnostic_scenario not in scenarios or args.diagnostic_seed not in seeds:
            raise ValueError("Diagnostic scenario and seed must be frozen CP8 identities")
        scenarios = [str(args.diagnostic_scenario)]
        seeds = [int(args.diagnostic_seed)]
        repetitions = int(args.diagnostic_repetitions)
        if repetitions < 1:
            raise ValueError("Diagnostic repetition count must be positive")
    elif (OUTPUT_DIR / "robustness_repetitions.csv").exists():
        raise FileExistsError("Complete CP8 robustness outputs already exist")

    all_repetitions: list[pd.DataFrame] = []
    seed_summaries: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    equivalence_rows: list[dict[str, Any]] = []
    relocation_by_scenario = {
        item["scenario"]: item for item in config["frozen_relocations"]
    }
    for scenario in scenarios:
        scenario_index = config["random_number_generation"]["scenario_order"].index(
            scenario
        )
        relocation = relocation_by_scenario[scenario]
        ap_id = int(relocation["selected_AP_id"])
        reference_all = prepared.rss_train.loc[
            prepared.rss_train["scenario"].astype(str) == scenario
        ].reset_index(drop=True)
        rss_query_all = prepared.rss_val.loc[
            prepared.rss_val["scenario"].astype(str) == scenario
        ].reset_index(drop=True)
        rtt_query_all = prepared.rtt_val.loc[
            prepared.rtt_val["scenario"].astype(str) == scenario
        ].reset_index(drop=True)
        frozen_rps = frozen_population.loc[
            (frozen_population["scenario"].astype(str) == scenario)
            & frozen_population["included_in_frozen_population"]
        ][["scenario", "rp_key", "RP_x_m", "RP_y_m"]].sort_values(
            "rp_key", kind="stable"
        ).reset_index(drop=True)
        measured_control = controls.loc[
            (controls["scenario"].astype(str) == scenario)
            & (controls["control"].astype(str) == "measured_status_quo")
        ]
        if len(measured_control) != 1 or measured_control["status"].iloc[0] != "defined":
            raise RuntimeError("Measured original-layout baseline is unavailable")
        measured_rmse = float(measured_control["RMSE_m"].iloc[0])

        for seed in seeds:
            cell_started = time.perf_counter()
            seed_index = config["random_number_generation"]["model_seed_order"].index(
                int(seed)
            )
            log(f"Preparing {scenario}/seed{seed} exact solver lookup...")
            selected_predictions = relocated_predictions.loc[
                (relocated_predictions["scenario"].astype(str) == scenario)
                & (relocated_predictions["selected_AP_id"].astype(int) == ap_id)
                & (relocated_predictions["seed"].astype(int) == int(seed))
            ].copy()
            reference_structural = selected_predictions.loc[
                (selected_predictions["split"].astype(str) == "train_reference")
                & (selected_predictions["modality"].astype(str) == "RSS")
            ].sort_values("rp_key", kind="stable").reset_index(drop=True)
            rss_structural = selected_predictions.loc[
                (selected_predictions["split"].astype(str) == "validation_query")
                & (selected_predictions["modality"].astype(str) == "RSS")
            ].sort_values("rp_key", kind="stable").reset_index(drop=True)
            rtt_structural = selected_predictions.loc[
                (selected_predictions["split"].astype(str) == "validation_query")
                & (selected_predictions["modality"].astype(str) == "RTT")
            ].sort_values("rp_key", kind="stable").reset_index(drop=True)
            if rss_structural["rp_key"].astype(str).tolist() != rtt_structural[
                "rp_key"
            ].astype(str).tolist():
                raise RuntimeError("Selected query RSS/RTT structural domains are unpaired")

            reference_pool_frame = reference_pools.loc[
                (reference_pools["scenario"].astype(str) == scenario)
                & (reference_pools["selected_AP_id"].astype(int) == ap_id)
                & (reference_pools["seed"].astype(int) == int(seed))
            ].sort_values("rp_key", kind="stable")
            query_pool_frame = query_pools.loc[
                (query_pools["scenario"].astype(str) == scenario)
                & (query_pools["selected_AP_id"].astype(int) == ap_id)
                & (query_pools["seed"].astype(int) == int(seed))
            ].sort_values("rp_key", kind="stable")
            reference_pool = reference_pool_frame[
                "RSS_residual_measured_minus_predicted_dB"
            ].to_numpy(dtype=float)
            query_rss_pool = query_pool_frame[
                "RSS_residual_measured_minus_predicted_dB"
            ].to_numpy(dtype=float)
            query_rtt_pool = query_pool_frame[
                "RTT_residual_measured_minus_predicted_m"
            ].to_numpy(dtype=float)
            if not (
                np.isfinite(reference_pool).all()
                and np.isfinite(query_rss_pool).all()
                and np.isfinite(query_rtt_pool).all()
            ):
                raise RuntimeError("Frozen residual pool contains nonfinite value")

            rss_state = build_fast_rss_state(
                reference_all,
                rss_query_all,
                frozen_rps,
                reference_structural,
                rss_structural,
                ap_id=ap_id,
                k=int(frozen_positioning["rss"]["k"]),
            )
            rtt_lookup = build_rtt_lookup(
                rtt_query_all,
                frozen_rps,
                rtt_structural,
                query_rtt_pool,
                ap_id=ap_id,
                loss=str(frozen_positioning["rtt"]["loss"]),
            )
            maximum_difference = verify_fast_path_exactly(
                config=config,
                frozen_positioning=frozen_positioning,
                scenario_index=scenario_index,
                seed_index=seed_index,
                reference_all=reference_all,
                rss_query_all=rss_query_all,
                rtt_query_all=rtt_query_all,
                frozen_rps=frozen_rps,
                ap_id=ap_id,
                reference_structural=reference_structural,
                rss_structural=rss_structural,
                rtt_structural=rtt_structural,
                reference_pool=reference_pool,
                query_rss_pool=query_rss_pool,
                query_rtt_pool=query_rtt_pool,
                rss_state=rss_state,
                rtt_lookup=rtt_lookup,
            )
            equivalence_rows.append(
                {
                    "scenario": scenario,
                    "seed": int(seed),
                    "first_frozen_draw_max_abs_position_difference_m": maximum_difference,
                    "success_flags_identical": True,
                }
            )
            log(f"Running fixed {repetitions} repetitions: {scenario}/seed{seed}...")
            repetitions_frame, failure_counts = simulate_cell(
                config=config,
                frozen_positioning=frozen_positioning,
                scenario=scenario,
                seed=int(seed),
                scenario_index=scenario_index,
                seed_index=seed_index,
                repetitions=repetitions,
                rss_state=rss_state,
                rtt_lookup=rtt_lookup,
                reference_pool=reference_pool,
                query_rss_pool=query_rss_pool,
                measured_baseline_rmse=measured_rmse,
            )
            all_repetitions.append(repetitions_frame)
            twin_origin = controls.loc[
                (controls["scenario"].astype(str) == scenario)
                & (controls["control"].astype(str) == "twin_origin")
                & (controls["seed"].astype(int) == int(seed))
            ]
            original_candidate = unperturbed.loc[
                (unperturbed["scenario"].astype(str) == scenario)
                & (unperturbed["seed"].astype(int) == int(seed))
            ]
            summary = summarize_seed_repetitions(
                repetitions_frame,
                confidence_quantile=float(
                    config["precision"]["two_sided_normal_quantile"]
                ),
            )
            summary.update(
                {
                    "scenario": scenario,
                    "selected_AP_id": ap_id,
                    "candidate_id": str(relocation["candidate_id"]),
                    "seed": int(seed),
                    "measured_original_layout_RMSE_m": measured_rmse,
                    "fixed_twin_origin_RMSE_m": float(twin_origin["RMSE_m"].iloc[0]),
                    "unperturbed_relocated_RMSE_m": float(
                        original_candidate[
                            "unperturbed_reconstructed_RMSE_m"
                        ].iloc[0]
                    ),
                    "elapsed_seconds": float(time.perf_counter() - cell_started),
                }
            )
            seed_summaries.append(summary)
            for rp_index, count in enumerate(failure_counts):
                failure_rows.append(
                    {
                        "scenario": scenario,
                        "seed": int(seed),
                        "rp_key": rss_state.query_rp_keys[rp_index],
                        "n_fixed_repetitions": int(repetitions),
                        "n_hybrid_failure_repetitions": int(count),
                        "hybrid_failure_frequency": float(count / repetitions),
                    }
                )

    repetitions_table = pd.concat(all_repetitions, ignore_index=True)
    per_seed_table = pd.DataFrame(seed_summaries).sort_values(
        ["scenario", "seed"], kind="stable"
    ).reset_index(drop=True)
    failure_table = pd.DataFrame(failure_rows).sort_values(
        ["scenario", "seed", "rp_key"], kind="stable"
    ).reset_index(drop=True)
    equivalence_table = pd.DataFrame(equivalence_rows)
    if diagnostic:
        diagnostic_dir = Path(args.diagnostic_output_dir).resolve()
        if diagnostic_dir.exists():
            raise FileExistsError(f"Diagnostic output exists: {diagnostic_dir}")
        diagnostic_dir.mkdir(parents=True)
        repetitions_table.to_csv(diagnostic_dir / "diagnostic_repetitions.csv", index=False)
        per_seed_table.to_csv(diagnostic_dir / "diagnostic_summary.csv", index=False)
        failure_table.to_csv(diagnostic_dir / "diagnostic_failures_by_rp.csv", index=False)
        equivalence_table.to_csv(diagnostic_dir / "diagnostic_exact_equivalence.csv", index=False)
        save_json(
            diagnostic_dir / "diagnostic_manifest.json",
            {
                "status": "diagnostic_only_not_scientific",
                "scenario": args.diagnostic_scenario,
                "seed": int(args.diagnostic_seed),
                "repetitions": repetitions,
                "official_test_artifacts_accessed": False,
                "elapsed_seconds": float(time.perf_counter() - started),
            },
        )
        log("Diagnostic execution complete; no scientific output was changed")
        return

    expected_rows = 5 * 5 * 9604
    if len(repetitions_table) != expected_rows:
        raise RuntimeError("Fixed CP8 robustness repetition total is incomplete")
    multiseed_table = multiseed_summary(per_seed_table)
    tables = {
        "robustness_repetitions.csv": repetitions_table,
        "robustness_per_seed_summary.csv": per_seed_table,
        "robustness_multiseed_summary.csv": multiseed_table,
        "robustness_failures_by_rp.csv": failure_table,
        "fast_path_exact_equivalence.csv": equivalence_table,
    }
    for filename, frame in tables.items():
        frame.to_csv(OUTPUT_DIR / filename, index=False)
    manifest = {
        "checkpoint": "8_robustness",
        "stage": "robustness_of_frozen_validation_selected_relocations",
        "status": "complete",
        "command": " ".join(sys.argv),
        "started_utc": started_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": float(time.perf_counter() - started),
        "input_freeze_manifest_sha256": sha256_file(
            OUTPUT_DIR / "input_freeze_manifest.json"
        ),
        "config_sha256": sha256_file(CONFIG_PATH),
        "implementation_sha256": {
            "experiments/run_cp8_relocation_robustness.py": sha256_file(Path(__file__)),
            "planning/relocation_robustness.py": sha256_file(
                PROJECT_ROOT / "planning" / "relocation_robustness.py"
            ),
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "platform": platform.platform(),
        },
        "fixed_repetitions_per_scenario_and_seed": 9604,
        "n_scenario_seed_cells": 25,
        "n_total_fixed_repetitions": int(len(repetitions_table)),
        "adaptive_extension_or_stopping_performed": False,
        "AP_or_candidate_reselection_performed": False,
        "models_trained_tuned_or_selected": 0,
        "official_test_artifacts_accessed": False,
        "output_rows": {name: int(len(frame)) for name, frame in tables.items()},
        "output_sha256": {
            name: sha256_file(OUTPUT_DIR / name) for name in tables
        },
    }
    save_json(OUTPUT_DIR / "run_manifest.json", manifest)
    log(f"Complete in {manifest['elapsed_seconds']:.1f} seconds: {OUTPUT_DIR}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic-scenario")
    parser.add_argument("--diagnostic-seed", type=int)
    parser.add_argument("--diagnostic-repetitions", type=int, default=3)
    parser.add_argument(
        "--diagnostic-output-dir",
        default=str(PROJECT_ROOT / "tmp" / "cp8_robustness_smoke"),
    )
    args = parser.parse_args()
    if (args.diagnostic_scenario is None) != (args.diagnostic_seed is None):
        parser.error("Diagnostic execution requires both scenario and seed")
    return args


if __name__ == "__main__":
    main(parse_args())
