# ============================================================
# experiments/run_cp11_link_aware_relocation.py
# ------------------------------------------------------------
# Purpose:
# - Freeze and execute the CP11 held-out-AP joint-availability and conditional
#   magnitude validation.
# - If both prespecified validation gates pass, propagate joint link states
#   through the already-frozen CP8 relocations and CP1 hybrid positioning.
#
# Scientific protocol:
# - Official-test artifacts are forbidden.
# - Frozen CP8 APs/coordinates and CP1 positioning are verified, never changed.
# - Every availability/RSS/RTT seed combination is retained.
# - Monte Carlo repetitions and RNG streams are fixed before outcomes.
# ============================================================

"""Evaluate link-aware relocation using training and validation information only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost
from xgboost import XGBClassifier, XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_REPO = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from availability.link_availability import (  # noqa: E402
    FEATURES_FULL_WALL_CONTEXT,
    load_wall_geometries,
)
from availability.link_aware_relocation import (  # noqa: E402
    JOINT_STATE_CODES,
    JOINT_STATE_COUNT_COLUMNS,
    JOINT_STATE_NAMES,
    CP11Targets,
    add_joint_probability_scores,
    build_toggle_rtt_state,
    cell_rngs,
    conditional_magnitude_metrics,
    fit_conditional_magnitude_model,
    fit_joint_availability_model,
    heldout_joint_split,
    heldout_magnitude_split,
    hybrid_from_joint_states,
    joint_probability_metrics,
    joint_training_prevalence,
    positioning_batch_metrics,
    predict_xgb_best_iteration,
    protocol_entropy,
    reconstruct_cp11_targets,
    rss_usable_from_state,
    rtt_usable_from_state,
    sample_joint_states,
    supported_state_codes,
    verify_joint_probabilities,
)
from planning.relocation_robustness import (  # noqa: E402
    build_fast_rss_state,
    required_bernoulli_repetitions,
)
from positioning.data_preparation import (  # noqa: E402
    SCENARIO_SCALES_M_PER_GRID_UNIT,
    prepare_measured_geometry,
)
from positioning.metrics import add_positioning_error  # noqa: E402
from positioning.relocation_compatible_validation import (  # noqa: E402
    compute_relocation_compatible_features,
)
from positioning.unseen_ap_validation import (  # noqa: E402
    run_frozen_positioning_branches,
)


CONFIG_PATH = PROJECT_ROOT / "config" / "cp11_link_aware_relocation.json"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cp11"
MODEL_DIR = OUTPUT_DIR / "models"
SHARD_DIR = OUTPUT_DIR / "shards"
BATCH_SIZE = 64


def log(message: str) -> None:
    print(f"[cp11] {message}", flush=True)


def load_json(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def json_compatible(value: Any) -> Any:
    """Convert NumPy scalars/nonfinite audit values for strict JSON output."""
    if isinstance(value, dict):
        return {str(key): json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_compatible(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def forbidden_path(path: Path) -> bool:
    resolved = Path(path).resolve()
    parts = [part.lower() for part in resolved.parts]
    return "predictions" in parts or "test" in resolved.name.lower()


def software_versions() -> dict[str, str]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
    }


# ============================================================
# Section 1 - Protected preflight and protocol freeze
# ============================================================

def _validated_relocations(config: dict[str, Any]) -> list[dict[str, Any]]:
    decision_path = PROJECT_ROOT / config["source_protocol"]["cp8_frozen_decisions"]
    decisions = load_json(decision_path)["decisions"]
    selected = {
        row["scenario"]: row
        for row in decisions
        if row["validation_decision"] == "validation_selected_virtual_relocation"
    }
    configured = {row["scenario"]: row for row in config["frozen_relocations"]}
    if set(selected) != set(configured):
        raise RuntimeError("CP11 frozen relocation scenarios differ from CP8")
    for scenario, expected in configured.items():
        observed = selected[scenario]
        comparisons = {
            "selected_AP_id": observed["selected_AP_id"],
            "relocated_x_grid": observed["selected_candidate_x_grid"],
            "relocated_y_grid": observed["selected_candidate_y_grid"],
        }
        for key, value in comparisons.items():
            if not np.isclose(float(value), float(expected[key]), rtol=0.0, atol=0.0):
                raise RuntimeError(f"Frozen relocation mismatch: {scenario}/{key}")
    return list(config["frozen_relocations"])


def _protected_dependencies(config: dict[str, Any], cp10: dict[str, Any]) -> list[Path]:
    paths = [
        CONFIG_PATH,
        PROJECT_ROOT / config["source_protocol"]["cp10_config"],
        PROJECT_ROOT / config["source_protocol"]["cp10_frozen_protocol"],
        PROJECT_ROOT / config["source_protocol"]["cp8_frozen_decisions"],
        PROJECT_ROOT / config["source_protocol"]["cp8_frozen_population"],
        PROJECT_ROOT / config["source_protocol"]["cp1_positioning"],
        PROJECT_ROOT / "checkpoint_reports" / "CP_8_relocation_validation_selection.md",
        PROJECT_ROOT / "checkpoint_reports" / "CP_8_relocation_robustness.md",
        PROJECT_ROOT / "checkpoint_reports" / "CP_10_floorplan_link_availability.md",
        PROJECT_ROOT / "config" / "cp8_relocation_robustness.json",
        PROJECT_ROOT / "availability" / "link_availability.py",
        PROJECT_ROOT / "availability" / "link_aware_relocation.py",
        PROJECT_ROOT / "positioning" / "data_preparation.py",
        PROJECT_ROOT / "positioning" / "rss_knn.py",
        PROJECT_ROOT / "positioning" / "rtt_multilateration.py",
        PROJECT_ROOT / "positioning" / "hybrid_fusion.py",
        PROJECT_ROOT / "positioning" / "relocation_compatible_validation.py",
        PROJECT_ROOT / "planning" / "relocation_robustness.py",
        PROJECT_ROOT / "experiments" / "run_cp11_link_aware_relocation.py",
        REFERENCE_REPO / cp10["floorplan_source"],
    ]
    for relative in cp10["raw_sources"].values():
        paths.append(REFERENCE_REPO / relative)
    for relative in cp10["coordinate_sources"].values():
        paths.append(REFERENCE_REPO / relative)
    for relative in cp10["partition_sources"].values():
        paths.append(REFERENCE_REPO / relative)
    resolved = [Path(path).resolve() for path in paths]
    for path in resolved:
        if forbidden_path(path):
            raise RuntimeError(f"CP11 protected dependency is test/prediction scoped: {path}")
        if not path.is_file():
            raise FileNotFoundError(path)
    return list(dict.fromkeys(resolved))


def freeze_protocol(config: dict[str, Any]) -> tuple[CP11Targets, dict[str, Any]]:
    cp10 = load_json(PROJECT_ROOT / config["source_protocol"]["cp10_config"])
    if cp10["scope"]["official_test_access_allowed"] is not False:
        raise RuntimeError("CP10 source scope is not test-protected")
    relocations = _validated_relocations(config)

    precision = config["monte_carlo"]
    derived_n = required_bernoulli_repetitions(
        two_sided_normal_quantile=float(precision["two_sided_normal_quantile"]),
        maximum_worst_case_half_width=float(precision["maximum_worst_case_half_width"]),
    )
    if int(derived_n) != int(precision["fixed_repetitions_per_scenario_and_model_combination"]):
        raise RuntimeError("CP11 repetition count differs from the frozen CP8 precision rule")
    digest, entropy = protocol_entropy(precision["protocol_label"])
    if digest != precision["protocol_label_sha256"]:
        raise RuntimeError("CP11 RNG protocol-label hash mismatch")
    if int(entropy) != int(precision["base_entropy_first_128_sha256_bits_big_endian"]):
        raise RuntimeError("CP11 RNG entropy mismatch")

    targets = reconstruct_cp11_targets(REFERENCE_REPO, cp10)
    support = targets.state_support.set_index("state")["n_repetitions"].astype(int).to_dict()
    if int(support["RTT_only"]) != 0:
        raise RuntimeError("The frozen structural-zero joint-state rule no longer matches raw data")
    for state in ["neither", "RSS_only", "both"]:
        if int(support[state]) <= 0:
            raise RuntimeError(f"Required supported joint state is absent: {state}")
    state_codes = supported_state_codes(targets.state_support)
    if state_codes != (0, 1, 3):
        raise RuntimeError(f"Unexpected CP11 supported state codes: {state_codes}")

    population_path = PROJECT_ROOT / config["source_protocol"]["cp8_frozen_population"]
    population = pd.read_csv(population_path)
    expected_scenarios = [row["scenario"] for row in relocations]
    counts = population.loc[population["scenario"].isin(expected_scenarios)].groupby("scenario").size()
    if set(counts.index) != set(expected_scenarios) or (counts <= 0).any():
        raise RuntimeError("Frozen CP8 validation population is incomplete")

    dependencies = _protected_dependencies(config, cp10)
    protocol = {
        "checkpoint": "11",
        "status": "frozen_before_model_training_or_positioning_outcomes",
        "config": config,
        "supported_joint_state_codes": list(state_codes),
        "joint_state_support": targets.state_support.to_dict(orient="records"),
        "n_active_coordinate_APs": int(
            targets.joint.loc[targets.joint["coordinate_available"].astype(bool), ["scenario", "AP_id_raw"]]
            .drop_duplicates()
            .shape[0]
        ),
        "frozen_population_counts": {str(k): int(v) for k, v in counts.items()},
        "fixed_model_combinations_per_scenario": 125,
        "fixed_repetitions_per_model_combination": int(derived_n),
        "protected_dependency_sha256": {
            str(path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path): sha256(path)
            for path in dependencies
        },
        "official_test_artifacts_accessed": False,
        "saved_official_test_predictions_accessed": False,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    targets.state_support.to_csv(OUTPUT_DIR / "joint_state_support.csv", index=False)
    targets.joint[
        [
            "scenario",
            "AP_id_raw",
            "rp_key",
            "partition",
            "coordinate_available",
            "n_total",
            *JOINT_STATE_COUNT_COLUMNS.values(),
        ]
    ].to_csv(OUTPUT_DIR / "joint_state_identity_counts.csv", index=False)
    targets.magnitude[
        [
            "scenario",
            "AP_id_raw",
            "rp_key",
            "partition",
            "modality",
            "coordinate_available",
            "n_total",
            "n_usable",
            "target_observed",
            "conditional_target",
        ]
    ].to_csv(OUTPUT_DIR / "conditional_magnitude_identity_targets.csv", index=False)
    save_json(OUTPUT_DIR / "frozen_protocol.json", protocol)
    return targets, protocol


def verify_frozen_protocol(config: dict[str, Any]) -> dict[str, Any]:
    path = OUTPUT_DIR / "frozen_protocol.json"
    if not path.is_file():
        raise FileNotFoundError("Run CP11 preflight before model training")
    protocol = load_json(path)
    if protocol["config"] != config:
        raise RuntimeError("CP11 configuration changed after protocol freeze")
    for relative, expected_hash in protocol["protected_dependency_sha256"].items():
        candidate = Path(relative)
        path = candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
        if sha256(path) != expected_hash:
            raise RuntimeError(f"Frozen CP11 dependency changed: {path}")
    return protocol


# ============================================================
# Section 2 - Model training, resumable shards, and validation gates
# ============================================================

def active_ap_inventory(targets: CP11Targets) -> pd.DataFrame:
    return (
        targets.joint.loc[
            targets.joint["coordinate_available"].astype(bool), ["scenario", "AP_id_raw"]
        ]
        .drop_duplicates()
        .sort_values(["scenario", "AP_id_raw"])
        .reset_index(drop=True)
    )


def _model_parameters(config: dict[str, Any], component: str) -> dict[str, Any]:
    source = (
        config["joint_availability"]["model"]
        if component == "joint"
        else config["conditional_magnitude"]["model"]
    )
    excluded = {"family", "sample_weighting"}
    return {key: value for key, value in source.items() if key not in excluded}


def _stem(scenario: str, ap_id: int, component: str, seed: int) -> str:
    return f"{scenario}_AP{int(ap_id)}_{component}_seed{int(seed)}"


def _joint_shard(
    targets: CP11Targets,
    config: dict[str, Any],
    scenario: str,
    ap_id: int,
    seed: int,
    *,
    output_root: Path,
    resume: bool,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    stem = _stem(scenario, ap_id, "joint", seed)
    model_path = output_root / "models" / "joint_availability" / f"{stem}_best.ubj"
    prediction_path = output_root / "shards" / f"{stem}_predictions.csv"
    metadata_path = output_root / "shards" / f"{stem}_metadata.json"
    history_path = output_root / "shards" / f"{stem}_history.csv"
    if resume and all(path.is_file() for path in [model_path, prediction_path, metadata_path, history_path]):
        return pd.read_csv(prediction_path), load_json(metadata_path), pd.read_csv(history_path)

    fitting, early, evaluation = heldout_joint_split(targets.joint, scenario, ap_id)
    state_codes = supported_state_codes(targets.state_support)
    fitted = fit_joint_availability_model(
        fitting,
        early,
        evaluation,
        state_codes=state_codes,
        features=FEATURES_FULL_WALL_CONTEXT,
        parameters=_model_parameters(config, "joint"),
        seed=seed,
    )
    scored = add_joint_probability_scores(evaluation, fitted.probabilities)
    scored.insert(0, "seed", int(seed))
    scored.insert(0, "model_family", "XGBoost_joint_full_wall_context")
    metrics = {
        "scenario": scenario,
        "heldout_AP_id": int(ap_id),
        "component": "joint_availability",
        "seed": int(seed),
        **joint_probability_metrics(scored),
        "best_iteration": int(fitted.best_iteration),
        "stopping_iteration": int(fitted.stopping_iteration),
        "best_early_stopping_log_loss": float(fitted.best_validation_log_loss),
        "n_fitting_identities": int(len(fitting)),
        "n_early_stopping_identities": int(len(early)),
        "n_evaluation_identities": int(len(evaluation)),
        "supported_state_codes": list(fitted.supported_state_codes),
    }
    history = pd.DataFrame(
        {
            "iteration": np.arange(len(fitted.validation_history), dtype=int),
            "validation_mlogloss": fitted.validation_history,
        }
    )
    history.insert(0, "seed", int(seed))
    history.insert(0, "heldout_AP_id", int(ap_id))
    history.insert(0, "scenario", scenario)
    for path in [model_path.parent, prediction_path.parent]:
        path.mkdir(parents=True, exist_ok=True)
    fitted.model.save_model(model_path)
    scored.to_csv(prediction_path, index=False)
    history.to_csv(history_path, index=False)
    save_json(metadata_path, metrics)
    return scored, metrics, history


def _magnitude_shard(
    targets: CP11Targets,
    config: dict[str, Any],
    scenario: str,
    ap_id: int,
    modality: str,
    seed: int,
    *,
    output_root: Path,
    resume: bool,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    component = f"{modality.lower()}_magnitude"
    stem = _stem(scenario, ap_id, component, seed)
    model_path = output_root / "models" / "conditional_magnitude" / f"{stem}_best.ubj"
    prediction_path = output_root / "shards" / f"{stem}_predictions.csv"
    metadata_path = output_root / "shards" / f"{stem}_metadata.json"
    history_path = output_root / "shards" / f"{stem}_history.csv"
    if resume and all(path.is_file() for path in [model_path, prediction_path, metadata_path, history_path]):
        return pd.read_csv(prediction_path), load_json(metadata_path), pd.read_csv(history_path)

    fitting, early, evaluation = heldout_magnitude_split(
        targets.magnitude, scenario, ap_id, modality
    )
    fitted = fit_conditional_magnitude_model(
        fitting,
        early,
        evaluation,
        features=FEATURES_FULL_WALL_CONTEXT,
        parameters=_model_parameters(config, "magnitude"),
        seed=seed,
    )
    scored = evaluation[
        [
            "scenario",
            "AP_id_raw",
            "rp_key",
            "partition",
            "modality",
            "n_total",
            "n_usable",
            "conditional_target",
        ]
    ].copy()
    scored["predicted_value"] = fitted.predictions
    scored["residual_predicted_minus_measured"] = (
        scored["predicted_value"] - scored["conditional_target"]
    )
    scored.insert(0, "seed", int(seed))
    scored.insert(0, "model_family", "XGBoost_conditional_magnitude_full_wall_context")
    values = conditional_magnitude_metrics(
        evaluation["conditional_target"].to_numpy(dtype=float), fitted.predictions
    )
    metrics = {
        "scenario": scenario,
        "heldout_AP_id": int(ap_id),
        "component": f"{modality}_conditional_magnitude",
        "modality": modality,
        "seed": int(seed),
        **values,
        "best_iteration": int(fitted.best_iteration),
        "stopping_iteration": int(fitted.stopping_iteration),
        "best_early_stopping_RMSE": float(fitted.best_validation_rmse),
        "n_fitting_identities": int(len(fitting)),
        "n_early_stopping_identities": int(len(early)),
        "n_evaluation_identities": int(len(evaluation)),
        "fitting_constant_value": float(fitting["conditional_target"].mean()),
    }
    history = pd.DataFrame(
        {
            "iteration": np.arange(len(fitted.validation_history), dtype=int),
            "validation_RMSE": fitted.validation_history,
        }
    )
    history.insert(0, "modality", modality)
    history.insert(0, "seed", int(seed))
    history.insert(0, "heldout_AP_id", int(ap_id))
    history.insert(0, "scenario", scenario)
    for path in [model_path.parent, prediction_path.parent]:
        path.mkdir(parents=True, exist_ok=True)
    fitted.model.save_model(model_path)
    scored.to_csv(prediction_path, index=False)
    history.to_csv(history_path, index=False)
    save_json(metadata_path, metrics)
    return scored, metrics, history


def _joint_baseline(
    fitting: pd.DataFrame,
    evaluation: pd.DataFrame,
    scenario: str,
    ap_id: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    prevalence = joint_training_prevalence(fitting)
    probabilities = np.repeat(prevalence[None, :], len(evaluation), axis=0)
    scored = add_joint_probability_scores(evaluation, probabilities)
    scored.insert(0, "seed", -1)
    scored.insert(0, "model_family", "fitting_prevalence")
    metrics = {
        "scenario": scenario,
        "heldout_AP_id": int(ap_id),
        "component": "joint_availability",
        "seed": -1,
        **joint_probability_metrics(scored),
    }
    return scored, metrics


def _magnitude_baseline(
    fitting: pd.DataFrame,
    evaluation: pd.DataFrame,
    scenario: str,
    ap_id: int,
    modality: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    constant = float(fitting["conditional_target"].mean())
    predicted = np.full(len(evaluation), constant, dtype=float)
    scored = evaluation[
        [
            "scenario",
            "AP_id_raw",
            "rp_key",
            "partition",
            "modality",
            "n_total",
            "n_usable",
            "conditional_target",
        ]
    ].copy()
    scored["predicted_value"] = predicted
    scored["residual_predicted_minus_measured"] = predicted - scored["conditional_target"]
    scored.insert(0, "seed", -1)
    scored.insert(0, "model_family", "fitting_constant")
    metrics = {
        "scenario": scenario,
        "heldout_AP_id": int(ap_id),
        "component": f"{modality}_conditional_magnitude",
        "modality": modality,
        "seed": -1,
        **conditional_magnitude_metrics(
            evaluation["conditional_target"].to_numpy(dtype=float), predicted
        ),
        "fitting_constant_value": constant,
    }
    return scored, metrics


def _scenario_and_macro_metrics(
    joint_predictions: pd.DataFrame,
    magnitude_predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for (scenario, model_family, seed), group in joint_predictions.groupby(
        ["scenario", "model_family", "seed"], sort=True
    ):
        rows.append(
            {
                "scenario": scenario,
                "component": "joint_availability",
                "modality": "JOINT",
                "model_family": model_family,
                "seed": int(seed),
                "primary_metric": "log_loss",
                "primary_value": float(group["identity_log_loss"].mean()),
                "n_identities": int(len(group)),
            }
        )
    for (scenario, modality, model_family, seed), group in magnitude_predictions.groupby(
        ["scenario", "modality", "model_family", "seed"], sort=True
    ):
        metrics = conditional_magnitude_metrics(
            group["conditional_target"].to_numpy(dtype=float),
            group["predicted_value"].to_numpy(dtype=float),
        )
        rows.append(
            {
                "scenario": scenario,
                "component": f"{modality}_conditional_magnitude",
                "modality": modality,
                "model_family": model_family,
                "seed": int(seed),
                "primary_metric": "RMSE",
                "primary_value": metrics["RMSE"],
                "MAE": metrics["MAE"],
                "P95_absolute_error": metrics["P95_absolute_error"],
                "n_identities": metrics["n_evaluated"],
            }
        )
    scenario_metrics = pd.DataFrame(rows)
    macro_rows = []
    for keys, group in scenario_metrics.groupby(
        ["component", "modality", "model_family", "seed", "primary_metric"], sort=True
    ):
        component, modality, model_family, seed, primary_metric = keys
        macro_rows.append(
            {
                "component": component,
                "modality": modality,
                "model_family": model_family,
                "seed": int(seed),
                "primary_metric": primary_metric,
                "scenario_macro_primary_value": float(group["primary_value"].mean()),
                "n_scenarios": int(group["scenario"].nunique()),
            }
        )
    return scenario_metrics, pd.DataFrame(macro_rows)


def validation_gate(macro: pd.DataFrame) -> dict[str, Any]:
    joint_model = macro.loc[
        macro["component"].eq("joint_availability")
        & macro["model_family"].eq("XGBoost_joint_full_wall_context")
    ]
    joint_baseline = macro.loc[
        macro["component"].eq("joint_availability")
        & macro["model_family"].eq("fitting_prevalence")
    ]
    joint_value = float(joint_model["scenario_macro_primary_value"].mean())
    joint_baseline_value = float(joint_baseline["scenario_macro_primary_value"].iloc[0])
    joint_pass = bool(np.isfinite(joint_value) and joint_value < joint_baseline_value)
    magnitude: dict[str, Any] = {}
    magnitude_pass = True
    for modality in ["RSS", "RTT"]:
        component = f"{modality}_conditional_magnitude"
        model = macro.loc[
            macro["component"].eq(component)
            & macro["model_family"].eq("XGBoost_conditional_magnitude_full_wall_context")
        ]
        baseline = macro.loc[
            macro["component"].eq(component)
            & macro["model_family"].eq("fitting_constant")
        ]
        value = float(model["scenario_macro_primary_value"].mean())
        baseline_value = float(baseline["scenario_macro_primary_value"].iloc[0])
        passed = bool(np.isfinite(value) and value < baseline_value)
        magnitude[modality] = {
            "multi_seed_mean_scenario_macro_RMSE": value,
            "fitting_constant_scenario_macro_RMSE": baseline_value,
            "passed": passed,
        }
        magnitude_pass = magnitude_pass and passed
    return {
        "joint_availability": {
            "multi_seed_mean_scenario_macro_log_loss": joint_value,
            "fitting_prevalence_scenario_macro_log_loss": joint_baseline_value,
            "passed": joint_pass,
        },
        "conditional_magnitude": magnitude,
        "all_gates_passed": bool(joint_pass and magnitude_pass),
    }


def train_and_validate(
    targets: CP11Targets,
    config: dict[str, Any],
    *,
    smoke: bool,
    resume: bool,
) -> dict[str, Any]:
    inventory = active_ap_inventory(targets)
    seeds = list(config["heldout_protocol"]["seeds"])
    output_root = OUTPUT_DIR / "smoke" if smoke else OUTPUT_DIR
    if smoke:
        inventory = inventory.loc[
            inventory["scenario"].eq("apartment") & inventory["AP_id_raw"].astype(int).eq(5)
        ]
        seeds = [11]
        log("Starting diagnostic one-AP/one-seed model smoke run")
    joint_predictions: list[pd.DataFrame] = []
    magnitude_predictions: list[pd.DataFrame] = []
    metrics: list[dict[str, Any]] = []
    histories: list[pd.DataFrame] = []
    total = len(inventory) * len(seeds) * 3
    completed = 0

    for item in inventory.itertuples(index=False):
        scenario = str(item.scenario)
        ap_id = int(item.AP_id_raw)
        fitting_joint, _, evaluation_joint = heldout_joint_split(targets.joint, scenario, ap_id)
        baseline_predictions, baseline_metrics = _joint_baseline(
            fitting_joint, evaluation_joint, scenario, ap_id
        )
        joint_predictions.append(baseline_predictions)
        metrics.append(baseline_metrics)
        for modality in ["RSS", "RTT"]:
            fitting_mag, _, evaluation_mag = heldout_magnitude_split(
                targets.magnitude, scenario, ap_id, modality
            )
            baseline_predictions, baseline_metrics = _magnitude_baseline(
                fitting_mag, evaluation_mag, scenario, ap_id, modality
            )
            magnitude_predictions.append(baseline_predictions)
            metrics.append(baseline_metrics)

        for seed in seeds:
            predicted, run_metrics, history = _joint_shard(
                targets,
                config,
                scenario,
                ap_id,
                seed,
                output_root=output_root,
                resume=resume,
            )
            joint_predictions.append(predicted)
            metrics.append(run_metrics)
            histories.append(history.assign(component="joint_availability"))
            completed += 1
            for modality in ["RSS", "RTT"]:
                predicted, run_metrics, history = _magnitude_shard(
                    targets,
                    config,
                    scenario,
                    ap_id,
                    modality,
                    seed,
                    output_root=output_root,
                    resume=resume,
                )
                magnitude_predictions.append(predicted)
                metrics.append(run_metrics)
                histories.append(history.assign(component=f"{modality}_conditional_magnitude"))
                completed += 1
            log(f"Models {completed}/{total}: {scenario}/AP{ap_id}/seed{seed}")

    joint_frame = pd.concat(joint_predictions, ignore_index=True)
    magnitude_frame = pd.concat(magnitude_predictions, ignore_index=True)
    metrics_frame = pd.DataFrame(metrics)
    history_frame = pd.concat(histories, ignore_index=True)
    scenario_metrics, macro_metrics = _scenario_and_macro_metrics(joint_frame, magnitude_frame)
    gate = validation_gate(macro_metrics)
    output_root.mkdir(parents=True, exist_ok=True)
    joint_frame.to_csv(output_root / "joint_availability_validation_predictions.csv", index=False)
    magnitude_frame.to_csv(output_root / "conditional_magnitude_validation_predictions.csv", index=False)
    metrics_frame.to_csv(output_root / "heldout_AP_model_metrics.csv", index=False)
    history_frame.to_csv(output_root / "training_history.csv", index=False)
    scenario_metrics.to_csv(output_root / "validation_metrics_by_scenario.csv", index=False)
    macro_metrics.to_csv(output_root / "validation_metrics_scenario_macro.csv", index=False)
    save_json(output_root / "validation_gate.json", gate)
    return gate


# ============================================================
# Section 3 - Arbitrary-coordinate predictions and frozen controls
# ============================================================

def _load_joint_model(scenario: str, ap_id: int, seed: int) -> tuple[XGBClassifier, dict[str, Any]]:
    stem = _stem(scenario, ap_id, "joint", seed)
    model_path = MODEL_DIR / "joint_availability" / f"{stem}_best.ubj"
    metadata = load_json(SHARD_DIR / f"{stem}_metadata.json")
    model = XGBClassifier()
    model.load_model(model_path)
    return model, metadata


def _load_magnitude_model(
    scenario: str,
    ap_id: int,
    modality: str,
    seed: int,
) -> tuple[XGBRegressor, dict[str, Any]]:
    component = f"{modality.lower()}_magnitude"
    stem = _stem(scenario, ap_id, component, seed)
    model_path = MODEL_DIR / "conditional_magnitude" / f"{stem}_best.ubj"
    metadata = load_json(SHARD_DIR / f"{stem}_metadata.json")
    model = XGBRegressor()
    model.load_model(model_path)
    return model, metadata


def arbitrary_coordinate_frame(
    rps: pd.DataFrame,
    *,
    scenario: str,
    ap_id: int,
    ap_x_grid: float,
    ap_y_grid: float,
    walls: dict[str, list[dict[str, Any]]],
) -> pd.DataFrame:
    rows = rps.loc[rps["scenario"].eq(str(scenario)), ["scenario", "rp_key", "RX_x", "RX_y"]].copy()
    rows["AP_id_raw"] = int(ap_id)
    rows["AP_x"] = float(ap_x_grid)
    rows["AP_y"] = float(ap_y_grid)
    features = compute_relocation_compatible_features(
        rows[["scenario", "RX_x", "RX_y", "AP_x", "AP_y"]], walls
    )
    for feature in FEATURES_FULL_WALL_CONTEXT:
        rows[feature] = features[feature].to_numpy(dtype=float)
    if not np.isfinite(rows[FEATURES_FULL_WALL_CONTEXT].to_numpy(dtype=float)).all():
        raise RuntimeError("CP11 arbitrary-coordinate feature generation is nonfinite")
    scale = SCENARIO_SCALES_M_PER_GRID_UNIT[str(scenario)]
    rows["AP_x_m"] = float(ap_x_grid) * scale
    rows["AP_y_m"] = float(ap_y_grid) * scale
    return rows.sort_values("rp_key", kind="stable").reset_index(drop=True)


def prepare_propagation_predictions(
    targets: CP11Targets,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    prepared = prepare_measured_geometry(REFERENCE_REPO)
    cp10 = load_json(PROJECT_ROOT / config["source_protocol"]["cp10_config"])
    walls = load_wall_geometries(REFERENCE_REPO / cp10["floorplan_source"])
    joint_rows: list[pd.DataFrame] = []
    magnitude_rows: list[pd.DataFrame] = []
    seeds = list(config["heldout_protocol"]["seeds"])

    for relocation in config["frozen_relocations"]:
        scenario = str(relocation["scenario"])
        ap_id = int(relocation["selected_AP_id"])
        coordinate_conditions = {
            "twin_origin": (
                float(relocation["origin_x_grid"]),
                float(relocation["origin_y_grid"]),
            ),
            "frozen_relocation": (
                float(relocation["relocated_x_grid"]),
                float(relocation["relocated_y_grid"]),
            ),
        }
        for condition, (ap_x, ap_y) in coordinate_conditions.items():
            frames = {
                "train_reference": arbitrary_coordinate_frame(
                    prepared.train_rps,
                    scenario=scenario,
                    ap_id=ap_id,
                    ap_x_grid=ap_x,
                    ap_y_grid=ap_y,
                    walls=walls,
                ),
                "validation_query": arbitrary_coordinate_frame(
                    prepared.val_rps,
                    scenario=scenario,
                    ap_id=ap_id,
                    ap_x_grid=ap_x,
                    ap_y_grid=ap_y,
                    walls=walls,
                ),
            }
            for seed in seeds:
                joint_model, joint_metadata = _load_joint_model(scenario, ap_id, seed)
                state_codes = tuple(int(value) for value in joint_metadata["supported_state_codes"])
                rss_model, rss_metadata = _load_magnitude_model(scenario, ap_id, "RSS", seed)
                rtt_model, rtt_metadata = _load_magnitude_model(scenario, ap_id, "RTT", seed)
                for split, frame in frames.items():
                    matrix = frame[FEATURES_FULL_WALL_CONTEXT].to_numpy(dtype=np.float32)
                    probabilities = predict_xgb_best_iteration(
                        joint_model,
                        matrix,
                        best_iteration=int(joint_metadata["best_iteration"]),
                        state_codes=state_codes,
                    )
                    joint = frame[
                        ["scenario", "rp_key", "AP_id_raw", "AP_x", "AP_y", "AP_x_m", "AP_y_m"]
                    ].copy()
                    joint.insert(0, "seed", int(seed))
                    joint.insert(0, "split", split)
                    joint.insert(0, "condition", condition)
                    for code in JOINT_STATE_CODES:
                        joint[f"p_{JOINT_STATE_NAMES[code]}"] = probabilities[:, code]
                    joint_rows.append(joint)

                    rss_values = predict_xgb_best_iteration(
                        rss_model,
                        matrix,
                        best_iteration=int(rss_metadata["best_iteration"]),
                    )
                    rss = frame[
                        ["scenario", "rp_key", "AP_id_raw", "AP_x", "AP_y", "AP_x_m", "AP_y_m"]
                    ].copy()
                    rss.insert(0, "seed", int(seed))
                    rss.insert(0, "modality", "RSS")
                    rss.insert(0, "split", split)
                    rss.insert(0, "condition", condition)
                    rss["predicted_value"] = rss_values
                    magnitude_rows.append(rss)
                    if split == "validation_query":
                        rtt_values = predict_xgb_best_iteration(
                            rtt_model,
                            matrix,
                            best_iteration=int(rtt_metadata["best_iteration"]),
                        )
                        rtt = frame[
                            ["scenario", "rp_key", "AP_id_raw", "AP_x", "AP_y", "AP_x_m", "AP_y_m"]
                        ].copy()
                        rtt.insert(0, "seed", int(seed))
                        rtt.insert(0, "modality", "RTT")
                        rtt.insert(0, "split", split)
                        rtt.insert(0, "condition", condition)
                        rtt["predicted_value"] = rtt_values
                        magnitude_rows.append(rtt)
            log(f"Generated arbitrary-coordinate predictions: {scenario}/{condition}")

    joint_predictions = pd.concat(joint_rows, ignore_index=True)
    magnitude_predictions = pd.concat(magnitude_rows, ignore_index=True)
    joint_predictions.to_csv(OUTPUT_DIR / "propagation_joint_probabilities.csv", index=False)
    magnitude_predictions.to_csv(OUTPUT_DIR / "propagation_conditional_magnitudes.csv", index=False)
    return joint_predictions, magnitude_predictions


def measured_original_controls(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    prepared = prepare_measured_geometry(REFERENCE_REPO)
    frozen = load_json(PROJECT_ROOT / config["source_protocol"]["cp1_positioning"])
    population = pd.read_csv(
        PROJECT_ROOT / config["source_protocol"]["cp8_frozen_population"]
    )
    decisions = load_json(
        PROJECT_ROOT / config["source_protocol"]["cp8_frozen_decisions"]
    )["decisions"]
    decision_lookup = {row["scenario"]: row for row in decisions}
    estimate_rows: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    for relocation in config["frozen_relocations"]:
        scenario = str(relocation["scenario"])
        rps = population.loc[population["scenario"].eq(scenario), ["scenario", "rp_key"]].merge(
            prepared.val_rps,
            on=["scenario", "rp_key"],
            how="left",
            validate="one_to_one",
        )
        if rps[["RP_x_m", "RP_y_m"]].isna().any().any():
            raise RuntimeError(f"Frozen CP8 RPs do not match measured validation: {scenario}")
        branches = run_frozen_positioning_branches(
            prepared.rss_train.loc[prepared.rss_train["scenario"].eq(scenario)],
            prepared.rss_val.loc[prepared.rss_val["scenario"].eq(scenario)],
            prepared.rtt_val.loc[prepared.rtt_val["scenario"].eq(scenario)],
            rps,
            frozen,
        )
        hybrid = add_positioning_error(branches["HYBRID"])
        hybrid.insert(0, "condition", "measured_original")
        estimate_rows.append(hybrid)
        if not hybrid["success"].astype(bool).all():
            raise RuntimeError(f"Measured original is incomplete on frozen population: {scenario}")
        errors = hybrid["positioning_error_m"].to_numpy(dtype=float)
        rmse = float(np.sqrt(np.mean(errors**2)))
        expected = float(decision_lookup[scenario]["measured_status_quo_RMSE_m"])
        if not np.isclose(rmse, expected, rtol=0.0, atol=1e-12):
            raise RuntimeError(f"Measured CP8 control mismatch: {scenario}: {rmse} != {expected}")
        metric_rows.append(
            {
                "scenario": scenario,
                "n_RPs": int(len(hybrid)),
                "n_failures": 0,
                "RMSE_m": rmse,
                "median_error_m": float(np.median(errors)),
                "P95_error_m": float(np.percentile(errors, 95)),
                "frozen_CP8_RMSE_m": expected,
            }
        )
    estimates = pd.concat(estimate_rows, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)
    estimates.to_csv(OUTPUT_DIR / "measured_original_positioning.csv", index=False)
    metrics.to_csv(OUTPUT_DIR / "measured_original_metrics.csv", index=False)
    return estimates, metrics


def availability_change_summary(joint_predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    probability_columns = [f"p_{JOINT_STATE_NAMES[code]}" for code in JOINT_STATE_CODES]
    for keys, group in joint_predictions.groupby(["scenario", "split", "seed"], sort=True):
        scenario, split, seed = keys
        condition_means = group.groupby("condition", sort=True)[probability_columns].mean()
        if set(condition_means.index) != {"twin_origin", "frozen_relocation"}:
            raise RuntimeError("Incomplete origin/relocation probability comparison")
        for code in JOINT_STATE_CODES:
            column = f"p_{JOINT_STATE_NAMES[code]}"
            origin = float(condition_means.loc["twin_origin", column])
            relocated = float(condition_means.loc["frozen_relocation", column])
            rows.append(
                {
                    "scenario": scenario,
                    "split": split,
                    "availability_seed": int(seed),
                    "quantity": f"joint_state_{JOINT_STATE_NAMES[code]}",
                    "twin_origin_mean_probability": origin,
                    "relocation_mean_probability": relocated,
                    "relocation_minus_origin": relocated - origin,
                }
            )
        for modality, columns in {
            "RSS": ["p_RSS_only", "p_both"],
            "RTT": ["p_RTT_only", "p_both"],
        }.items():
            origin = float(condition_means.loc["twin_origin", columns].sum())
            relocated = float(condition_means.loc["frozen_relocation", columns].sum())
            rows.append(
                {
                    "scenario": scenario,
                    "split": split,
                    "availability_seed": int(seed),
                    "quantity": f"{modality}_usable",
                    "twin_origin_mean_probability": origin,
                    "relocation_mean_probability": relocated,
                    "relocation_minus_origin": relocated - origin,
                }
            )
    return pd.DataFrame(rows)


# ============================================================
# Section 4 - Fixed Cartesian-product Monte Carlo propagation
# ============================================================

def _select_joint_probabilities(
    joint: pd.DataFrame,
    scenario: str,
    condition: str,
    split: str,
    seed: int,
) -> tuple[np.ndarray, tuple[str, ...]]:
    selected = joint.loc[
        joint["scenario"].eq(scenario)
        & joint["condition"].eq(condition)
        & joint["split"].eq(split)
        & joint["seed"].astype(int).eq(int(seed))
    ].sort_values("rp_key", kind="stable")
    columns = [f"p_{JOINT_STATE_NAMES[code]}" for code in JOINT_STATE_CODES]
    probabilities = selected[columns].to_numpy(dtype=float)
    verify_joint_probabilities(probabilities)
    return probabilities, tuple(selected["rp_key"].astype(str))


def _select_magnitude(
    magnitude: pd.DataFrame,
    scenario: str,
    condition: str,
    split: str,
    modality: str,
    seed: int,
) -> pd.DataFrame:
    selected = magnitude.loc[
        magnitude["scenario"].eq(scenario)
        & magnitude["condition"].eq(condition)
        & magnitude["split"].eq(split)
        & magnitude["modality"].eq(modality)
        & magnitude["seed"].astype(int).eq(int(seed))
    ].copy()
    return selected.sort_values("rp_key", kind="stable").reset_index(drop=True)


def _support_vector(
    targets: CP11Targets,
    scenario: str,
    ap_id: int,
    modality: str,
    partition: str,
    rp_keys: tuple[str, ...],
) -> np.ndarray:
    selected = targets.magnitude.loc[
        targets.magnitude["scenario"].eq(scenario)
        & targets.magnitude["AP_id_raw"].astype(int).eq(int(ap_id))
        & targets.magnitude["modality"].eq(modality)
        & targets.magnitude["partition"].eq(partition),
        ["rp_key", "target_observed"],
    ]
    lookup = dict(zip(selected["rp_key"].astype(str), selected["target_observed"].astype(bool), strict=True))
    if set(lookup) != set(rp_keys):
        raise RuntimeError(f"Magnitude support does not cover authorized RPs: {scenario}/{modality}/{partition}")
    return np.asarray([lookup[key] for key in rp_keys], dtype=bool)


def _distribution(values: list[np.ndarray]) -> dict[str, float | int]:
    finite_parts = [np.asarray(part, dtype=float) for part in values if len(part)]
    data = np.concatenate(finite_parts) if finite_parts else np.empty(0, dtype=float)
    if not len(data):
        return {
            "n": 0,
            "mean": np.nan,
            "sample_std": np.nan,
            "median": np.nan,
            "P2_5": np.nan,
            "P97_5": np.nan,
        }
    return {
        "n": int(len(data)),
        "mean": float(np.mean(data)),
        "sample_std": float(np.std(data, ddof=1)) if len(data) > 1 else np.nan,
        "median": float(np.median(data)),
        "P2_5": float(np.percentile(data, 2.5)),
        "P97_5": float(np.percentile(data, 97.5)),
    }


def _exact_hybrid_for_state_draw(
    *,
    ap_id: int,
    measured_reference_rss: pd.DataFrame,
    measured_query_rss: pd.DataFrame,
    measured_query_rtt: pd.DataFrame,
    frozen_rps: pd.DataFrame,
    reference_magnitude: pd.DataFrame,
    query_rss_magnitude: pd.DataFrame,
    query_rtt_magnitude: pd.DataFrame,
    reference_states: np.ndarray,
    query_states: np.ndarray,
    frozen_positioning: dict[str, Any],
) -> pd.DataFrame:
    """Run one sampled state realization through the original CP1 functions."""
    unchanged_reference = measured_reference_rss.loc[
        measured_reference_rss["AP_id_raw"].astype(int) != int(ap_id)
    ].copy()
    unchanged_query_rss = measured_query_rss.loc[
        measured_query_rss["AP_id_raw"].astype(int) != int(ap_id)
    ].copy()
    unchanged_query_rtt = measured_query_rtt.loc[
        measured_query_rtt["AP_id_raw"].astype(int) != int(ap_id)
    ].copy()
    train_positions = measured_reference_rss[
        ["scenario", "rp_key", "RP_x_m", "RP_y_m"]
    ].drop_duplicates()
    query_positions = frozen_rps[
        ["scenario", "rp_key", "RP_x_m", "RP_y_m"]
    ].drop_duplicates()

    ref_selected = reference_magnitude.sort_values("rp_key", kind="stable").reset_index(drop=True)
    query_rss_selected = query_rss_magnitude.sort_values("rp_key", kind="stable").reset_index(drop=True)
    query_rtt_selected = query_rtt_magnitude.sort_values("rp_key", kind="stable").reset_index(drop=True)
    ref_valid = (
        rss_usable_from_state(reference_states[None, :])[0]
        & np.isfinite(ref_selected["predicted_value"].to_numpy(dtype=float))
        & (ref_selected["predicted_value"].to_numpy(dtype=float) > -200.0)
    )
    query_rss_valid = (
        rss_usable_from_state(query_states[None, :])[0]
        & np.isfinite(query_rss_selected["predicted_value"].to_numpy(dtype=float))
        & (query_rss_selected["predicted_value"].to_numpy(dtype=float) > -200.0)
    )
    query_rtt_values = query_rtt_selected["predicted_value"].to_numpy(dtype=float)
    query_rtt_valid = (
        rtt_usable_from_state(query_states[None, :])[0]
        & np.isfinite(query_rtt_values)
        & (query_rtt_values > 0.0)
        & (query_rtt_values < 100.0)
    )

    ref_selected = ref_selected.loc[ref_valid].merge(
        train_positions, on=["scenario", "rp_key"], how="left", validate="one_to_one"
    )
    ref_selected["RSS_dBm"] = ref_selected["predicted_value"]
    query_rss_selected = query_rss_selected.loc[query_rss_valid].merge(
        query_positions, on=["scenario", "rp_key"], how="left", validate="one_to_one"
    )
    query_rss_selected["RSS_dBm"] = query_rss_selected["predicted_value"]
    query_rtt_selected = query_rtt_selected.loc[query_rtt_valid].merge(
        query_positions, on=["scenario", "rp_key"], how="left", validate="one_to_one"
    )
    query_rtt_selected["RTT_m"] = query_rtt_selected["predicted_value"]
    order = ["scenario", "rp_key", "AP_id_raw"]
    # Reproduce the stable link ordering already frozen in the CP8A condition
    # builder. Without this order, SciPy may accumulate identical RTT residuals
    # in a different floating-point order and create a false sub-micrometre
    # diagnostic mismatch.
    reference = pd.concat(
        [unchanged_reference, ref_selected], ignore_index=True, sort=False
    ).sort_values(order, kind="stable").reset_index(drop=True)
    query_rss = pd.concat(
        [unchanged_query_rss, query_rss_selected], ignore_index=True, sort=False
    ).sort_values(order, kind="stable").reset_index(drop=True)
    query_rtt = pd.concat(
        [unchanged_query_rtt, query_rtt_selected], ignore_index=True, sort=False
    ).sort_values(order, kind="stable").reset_index(drop=True)
    return run_frozen_positioning_branches(
        reference,
        query_rss,
        query_rtt,
        frozen_rps,
        frozen_positioning,
    )["HYBRID"].sort_values("rp_key", kind="stable").reset_index(drop=True)


def simulate_model_combination(
    *,
    config: dict[str, Any],
    targets: CP11Targets,
    scenario: str,
    ap_id: int,
    scenario_index: int,
    availability_seed: int,
    rss_seed: int,
    rtt_seed: int,
    availability_seed_index: int,
    rss_seed_index: int,
    rtt_seed_index: int,
    prepared,
    frozen_rps: pd.DataFrame,
    measured_original_rmse: float,
    joint_predictions: pd.DataFrame,
    magnitude_predictions: pd.DataFrame,
    frozen_positioning: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    repetitions = int(config["monte_carlo"]["fixed_repetitions_per_scenario_and_model_combination"])
    confidence_quantile = float(config["monte_carlo"]["two_sided_normal_quantile"])
    entropy = int(config["monte_carlo"]["base_entropy_first_128_sha256_bits_big_endian"])
    reference_rng, query_rng = cell_rngs(
        entropy,
        scenario_index=scenario_index,
        availability_seed_index=availability_seed_index,
        rss_seed_index=rss_seed_index,
        rtt_seed_index=rtt_seed_index,
    )
    conditions = ["twin_origin", "frozen_relocation"]
    condition_states: dict[str, dict[str, Any]] = {}
    measured_reference = prepared.rss_train.loc[prepared.rss_train["scenario"].eq(scenario)]
    measured_query_rss = prepared.rss_val.loc[prepared.rss_val["scenario"].eq(scenario)]
    measured_query_rtt = prepared.rtt_val.loc[prepared.rtt_val["scenario"].eq(scenario)]

    reference_keys: tuple[str, ...] | None = None
    query_keys: tuple[str, ...] | None = None
    for condition in conditions:
        reference_probabilities, current_reference_keys = _select_joint_probabilities(
            joint_predictions, scenario, condition, "train_reference", availability_seed
        )
        query_probabilities, current_query_keys = _select_joint_probabilities(
            joint_predictions, scenario, condition, "validation_query", availability_seed
        )
        if reference_keys is None:
            reference_keys = current_reference_keys
            query_keys = current_query_keys
        elif reference_keys != current_reference_keys or query_keys != current_query_keys:
            raise RuntimeError("Common-random-number identity alignment failed")
        reference_magnitude = _select_magnitude(
            magnitude_predictions, scenario, condition, "train_reference", "RSS", rss_seed
        )
        query_rss_magnitude = _select_magnitude(
            magnitude_predictions, scenario, condition, "validation_query", "RSS", rss_seed
        )
        query_rtt_magnitude = _select_magnitude(
            magnitude_predictions, scenario, condition, "validation_query", "RTT", rtt_seed
        )
        rss_state = build_fast_rss_state(
            measured_reference,
            measured_query_rss,
            frozen_rps,
            reference_magnitude,
            query_rss_magnitude,
            ap_id=ap_id,
            k=int(frozen_positioning["rss"]["k"]),
        )
        rtt_state = build_toggle_rtt_state(
            measured_query_rtt,
            frozen_rps,
            query_rtt_magnitude,
            ap_id=ap_id,
            loss=str(frozen_positioning["rtt"]["loss"]),
        )
        if tuple(rss_state.reference_rp_keys) != current_reference_keys:
            raise RuntimeError("RSS/reference joint-state ordering mismatch")
        if tuple(rss_state.query_rp_keys) != current_query_keys:
            raise RuntimeError("RSS/query joint-state ordering mismatch")
        if tuple(rtt_state.query_rp_keys) != current_query_keys:
            raise RuntimeError("RTT/query joint-state ordering mismatch")
        condition_states[condition] = {
            "reference_probabilities": reference_probabilities,
            "query_probabilities": query_probabilities,
            "rss_state": rss_state,
            "rtt_state": rtt_state,
            "reference_magnitude": reference_magnitude,
            "query_rss_magnitude": query_rss_magnitude,
            "query_rtt_magnitude": query_rtt_magnitude,
        }
    assert reference_keys is not None and query_keys is not None

    support = {
        "reference_RSS": _support_vector(
            targets, scenario, ap_id, "RSS", "train", reference_keys
        ),
        "query_RSS": _support_vector(
            targets, scenario, ap_id, "RSS", "validation", query_keys
        ),
        "query_RTT": _support_vector(
            targets, scenario, ap_id, "RTT", "validation", query_keys
        ),
    }
    first_draw_max_difference = np.nan
    if availability_seed_index == 0 and rss_seed_index == 0 and rtt_seed_index == 0:
        verification_reference_rng, verification_query_rng = cell_rngs(
            entropy,
            scenario_index=scenario_index,
            availability_seed_index=availability_seed_index,
            rss_seed_index=rss_seed_index,
            rtt_seed_index=rtt_seed_index,
        )
        first_reference_uniform = verification_reference_rng.random((1, len(reference_keys)))
        first_query_uniform = verification_query_rng.random((1, len(query_keys)))
        differences = []
        for condition in conditions:
            current = condition_states[condition]
            first_reference_states = sample_joint_states(
                current["reference_probabilities"], first_reference_uniform
            )[0]
            first_query_states = sample_joint_states(
                current["query_probabilities"], first_query_uniform
            )[0]
            fast, fast_success, _ = hybrid_from_joint_states(
                current["rss_state"],
                current["rtt_state"],
                first_reference_states[None, :],
                first_query_states[None, :],
                alpha_rss=float(frozen_positioning["hybrid"]["alpha_RSS"]),
            )
            exact = _exact_hybrid_for_state_draw(
                ap_id=ap_id,
                measured_reference_rss=measured_reference,
                measured_query_rss=measured_query_rss,
                measured_query_rtt=measured_query_rtt,
                frozen_rps=frozen_rps,
                reference_magnitude=current["reference_magnitude"],
                query_rss_magnitude=current["query_rss_magnitude"],
                query_rtt_magnitude=current["query_rtt_magnitude"],
                reference_states=first_reference_states,
                query_states=first_query_states,
                frozen_positioning=frozen_positioning,
            )
            exact_success = exact["success"].to_numpy(dtype=bool)
            if not np.array_equal(fast_success[0], exact_success):
                raise RuntimeError(f"CP11 fast-path success mismatch: {scenario}/{condition}")
            if exact_success.any():
                exact_positions = exact.loc[
                    exact_success, ["estimate_x_m", "estimate_y_m"]
                ].to_numpy(dtype=float)
                differences.append(
                    float(np.max(np.abs(fast[0, exact_success] - exact_positions)))
                )
        first_draw_max_difference = max(differences, default=0.0)
        if first_draw_max_difference > 1e-12:
            raise RuntimeError(
                f"CP11 fast path differs from frozen CP1 by {first_draw_max_difference} m"
            )
    primary_count = 0
    complete_counts = {condition: 0 for condition in conditions}
    failure_by_rp = {
        condition: np.zeros(len(query_keys), dtype=np.int64) for condition in conditions
    }
    state_counts = {
        condition: {
            "train_reference": np.zeros(4, dtype=np.int64),
            "validation_query": np.zeros(4, dtype=np.int64),
        }
        for condition in conditions
    }
    invalid_counts = {
        condition: {key: 0 for key in support} for condition in conditions
    }
    usable_counts = {
        condition: {key: 0 for key in support} for condition in conditions
    }
    out_support_counts = {
        condition: {key: 0 for key in support} for condition in conditions
    }
    delta_rmse_parts: list[np.ndarray] = []
    delta_median_parts: list[np.ndarray] = []
    delta_p95_parts: list[np.ndarray] = []
    relocation_measured_parts: list[np.ndarray] = []

    completed = 0
    while completed < repetitions:
        batch = min(BATCH_SIZE, repetitions - completed)
        reference_uniforms = reference_rng.random((batch, len(reference_keys)))
        query_uniforms = query_rng.random((batch, len(query_keys)))
        batch_metrics: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for condition in conditions:
            current = condition_states[condition]
            reference_states = sample_joint_states(
                current["reference_probabilities"], reference_uniforms
            )
            query_states = sample_joint_states(current["query_probabilities"], query_uniforms)
            for code in JOINT_STATE_CODES:
                state_counts[condition]["train_reference"][code] += int(
                    (reference_states == code).sum()
                )
                state_counts[condition]["validation_query"][code] += int(
                    (query_states == code).sum()
                )
            hybrid, success, invalid = hybrid_from_joint_states(
                current["rss_state"],
                current["rtt_state"],
                reference_states,
                query_states,
                alpha_rss=float(frozen_positioning["hybrid"]["alpha_RSS"]),
            )
            batch_metrics[condition] = positioning_batch_metrics(
                hybrid,
                success,
                current["rss_state"].truth_positions_m,
            )
            complete_counts[condition] += int(batch_metrics[condition][0].sum())
            failure_by_rp[condition] += (~success).sum(axis=0)
            modality_usable = {
                "reference_RSS": rss_usable_from_state(reference_states),
                "query_RSS": rss_usable_from_state(query_states),
                "query_RTT": rtt_usable_from_state(query_states),
            }
            for key in support:
                usable_counts[condition][key] += int(modality_usable[key].sum())
                invalid_counts[condition][key] += int(invalid[key].sum())
                out_support_counts[condition][key] += int(
                    (modality_usable[key] & ~support[key][None, :]).sum()
                )

        origin_complete, origin_rmse, origin_median, origin_p95 = batch_metrics["twin_origin"]
        relocation_complete, relocation_rmse, relocation_median, relocation_p95 = batch_metrics[
            "frozen_relocation"
        ]
        comparable = origin_complete & relocation_complete
        primary = comparable & (relocation_rmse < origin_rmse)
        primary_count += int(primary.sum())
        if comparable.any():
            delta_rmse_parts.append(relocation_rmse[comparable] - origin_rmse[comparable])
            delta_median_parts.append(relocation_median[comparable] - origin_median[comparable])
            delta_p95_parts.append(relocation_p95[comparable] - origin_p95[comparable])
        if relocation_complete.any():
            relocation_measured_parts.append(
                relocation_rmse[relocation_complete] - float(measured_original_rmse)
            )
        completed += batch

    fraction = primary_count / repetitions
    mcse = math.sqrt(fraction * (1.0 - fraction) / repetitions)
    rmse_distribution = _distribution(delta_rmse_parts)
    median_distribution = _distribution(delta_median_parts)
    p95_distribution = _distribution(delta_p95_parts)
    measured_distribution = _distribution(relocation_measured_parts)
    summary = {
        "scenario": scenario,
        "selected_AP_id": int(ap_id),
        "availability_seed": int(availability_seed),
        "RSS_magnitude_seed": int(rss_seed),
        "RTT_magnitude_seed": int(rtt_seed),
        "n_fixed_repetitions": int(repetitions),
        "n_primary_events": int(primary_count),
        "primary_event_frequency": float(fraction),
        "primary_Monte_Carlo_SE": float(mcse),
        "primary_95pct_Monte_Carlo_half_width": float(confidence_quantile * mcse),
        "twin_origin_complete_population_success_frequency": complete_counts["twin_origin"] / repetitions,
        "relocation_complete_population_success_frequency": complete_counts["frozen_relocation"] / repetitions,
        "first_frozen_draw_max_abs_position_difference_m": first_draw_max_difference,
        **{f"relocation_minus_origin_RMSE_{key}": value for key, value in rmse_distribution.items()},
        **{f"relocation_minus_origin_median_error_{key}": value for key, value in median_distribution.items()},
        **{f"relocation_minus_origin_P95_error_{key}": value for key, value in p95_distribution.items()},
        **{f"relocation_minus_measured_original_RMSE_{key}": value for key, value in measured_distribution.items()},
    }
    identity = {
        "scenario": scenario,
        "availability_seed": int(availability_seed),
        "RSS_magnitude_seed": int(rss_seed),
        "RTT_magnitude_seed": int(rtt_seed),
    }
    failure_rows = []
    for condition in conditions:
        for index, rp_key in enumerate(query_keys):
            failure_rows.append(
                {
                    **identity,
                    "condition": condition,
                    "rp_key": rp_key,
                    "n_positioning_failures": int(failure_by_rp[condition][index]),
                    "failure_frequency": float(failure_by_rp[condition][index] / repetitions),
                }
            )
    state_rows = []
    for condition in conditions:
        for split, counts in state_counts[condition].items():
            denominator = int(counts.sum())
            for code in JOINT_STATE_CODES:
                state_rows.append(
                    {
                        **identity,
                        "condition": condition,
                        "split": split,
                        "state_code": int(code),
                        "state": JOINT_STATE_NAMES[code],
                        "n_sampled": int(counts[code]),
                        "sampled_frequency": float(counts[code] / denominator),
                    }
                )
    event_rows = []
    for condition in conditions:
        for key in support:
            split, modality = key.split("_", 1)
            n_identities = len(support[key])
            denominator = repetitions * n_identities
            event_rows.append(
                {
                    **identity,
                    "condition": condition,
                    "domain": key,
                    "split": split,
                    "modality": modality,
                    "n_identity_draws": int(denominator),
                    "n_sampled_usable": int(usable_counts[condition][key]),
                    "n_invalid_magnitude_events": int(invalid_counts[condition][key]),
                    "n_out_of_observation_support_events": int(
                        out_support_counts[condition][key]
                    ),
                }
            )
    return summary, failure_rows, state_rows, event_rows


def propagation_summary(per_combination: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "primary_event_frequency",
        "primary_95pct_Monte_Carlo_half_width",
        "twin_origin_complete_population_success_frequency",
        "relocation_complete_population_success_frequency",
        "relocation_minus_origin_RMSE_mean",
        "relocation_minus_origin_RMSE_median",
        "relocation_minus_origin_RMSE_P2_5",
        "relocation_minus_origin_RMSE_P97_5",
        "relocation_minus_origin_median_error_mean",
        "relocation_minus_origin_P95_error_mean",
        "relocation_minus_measured_original_RMSE_mean",
    ]
    rows = []
    for scenario, group in per_combination.groupby("scenario", sort=True):
        row: dict[str, Any] = {
            "scenario": scenario,
            "n_model_combinations": int(len(group)),
        }
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            row[f"{metric}_mean_across_combinations"] = (
                float(np.mean(finite)) if len(finite) else np.nan
            )
            row[f"{metric}_sample_std_across_combinations"] = (
                float(np.std(finite, ddof=1)) if len(finite) > 1 else np.nan
            )
            row[f"{metric}_n_defined_combinations"] = int(len(finite))
        rows.append(row)
    return pd.DataFrame(rows)


def run_propagation(
    targets: CP11Targets,
    config: dict[str, Any],
    *,
    diagnostic_repetitions: int | None = None,
    worker_index: int | None = None,
    worker_count: int = 1,
    aggregate_only: bool = False,
) -> None:
    gate = load_json(OUTPUT_DIR / "validation_gate.json")
    if not gate["all_gates_passed"]:
        raise RuntimeError("CP11 validation gate failed; propagation is forbidden")
    joint_path = OUTPUT_DIR / "propagation_joint_probabilities.csv"
    magnitude_path = OUTPUT_DIR / "propagation_conditional_magnitudes.csv"
    measured_estimate_path = OUTPUT_DIR / "measured_original_positioning.csv"
    measured_metric_path = OUTPUT_DIR / "measured_original_metrics.csv"
    if joint_path.is_file() and magnitude_path.is_file():
        joint_predictions = pd.read_csv(joint_path)
        magnitude_predictions = pd.read_csv(magnitude_path)
    elif worker_index is not None or aggregate_only:
        raise RuntimeError("Prepare deterministic CP11 propagation inputs before workers")
    else:
        joint_predictions, magnitude_predictions = prepare_propagation_predictions(targets, config)
    if measured_estimate_path.is_file() and measured_metric_path.is_file():
        measured_estimates = pd.read_csv(measured_estimate_path)
        measured_metrics = pd.read_csv(measured_metric_path)
    elif worker_index is not None or aggregate_only:
        raise RuntimeError("Prepare measured CP11 controls before workers")
    else:
        measured_estimates, measured_metrics = measured_original_controls(config)
    availability_change = availability_change_summary(joint_predictions)
    if worker_index is None:
        availability_change.to_csv(
            OUTPUT_DIR / "predicted_availability_changes.csv", index=False
        )
    prepared = prepare_measured_geometry(REFERENCE_REPO)
    frozen_positioning = load_json(PROJECT_ROOT / config["source_protocol"]["cp1_positioning"])
    population = pd.read_csv(PROJECT_ROOT / config["source_protocol"]["cp8_frozen_population"])
    seeds = list(config["heldout_protocol"]["seeds"])

    if diagnostic_repetitions is not None:
        diagnostic_config = json.loads(json.dumps(config))
        diagnostic_config["monte_carlo"]["fixed_repetitions_per_scenario_and_model_combination"] = int(
            diagnostic_repetitions
        )
        work_config = diagnostic_config
        relocations = [config["frozen_relocations"][0]]
        seed_combinations = [(11, 11, 11)]
        output_root = OUTPUT_DIR / "smoke"
        log("Starting diagnostic propagation smoke run")
    else:
        work_config = config
        relocations = list(config["frozen_relocations"])
        seed_combinations = [
            (availability_seed, rss_seed, rtt_seed)
            for availability_seed in seeds
            for rss_seed in seeds
            for rtt_seed in seeds
        ]
        output_root = OUTPUT_DIR
    if worker_index is not None:
        if not 0 <= int(worker_index) < int(worker_count):
            raise ValueError("worker_index must lie in [0, worker_count)")
        if diagnostic_repetitions is not None or aggregate_only:
            raise ValueError("Worker execution cannot be diagnostic or aggregate-only")
    shard_dir = OUTPUT_DIR / "propagation_shards"
    protocol_hash = sha256(OUTPUT_DIR / "frozen_protocol.json")

    combination_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    state_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    all_cell_count = len(relocations) * len(seed_combinations)
    if worker_index is None:
        total = all_cell_count
    else:
        total = sum(
            1 for index in range(all_cell_count) if index % int(worker_count) == int(worker_index)
        )
    completed = 0
    global_cell_index = 0
    for relocation in relocations:
        scenario = str(relocation["scenario"])
        ap_id = int(relocation["selected_AP_id"])
        scenario_index = config["monte_carlo"]["scenario_order"].index(scenario)
        frozen_rps = population.loc[population["scenario"].eq(scenario), ["scenario", "rp_key"]].merge(
            prepared.val_rps,
            on=["scenario", "rp_key"],
            how="left",
            validate="one_to_one",
        )
        measured_rmse = float(
            measured_metrics.loc[measured_metrics["scenario"].eq(scenario), "RMSE_m"].iloc[0]
        )
        for availability_seed, rss_seed, rtt_seed in seed_combinations:
            assigned = worker_index is None or (
                global_cell_index % int(worker_count) == int(worker_index)
            )
            global_cell_index += 1
            if not assigned:
                continue
            shard_path = shard_dir / (
                f"{scenario}_availability{availability_seed}_"
                f"rss{rss_seed}_rtt{rtt_seed}.json"
            )
            expected_identity = {
                "scenario": scenario,
                "selected_AP_id": int(ap_id),
                "availability_seed": int(availability_seed),
                "RSS_magnitude_seed": int(rss_seed),
                "RTT_magnitude_seed": int(rtt_seed),
                "n_fixed_repetitions": int(
                    work_config["monte_carlo"][
                        "fixed_repetitions_per_scenario_and_model_combination"
                    ]
                ),
                "frozen_protocol_sha256": protocol_hash,
            }
            cached = None
            if diagnostic_repetitions is None and shard_path.is_file():
                candidate = load_json(shard_path)
                if all(candidate["identity"].get(key) == value for key, value in expected_identity.items()):
                    cached = candidate
            if cached is None:
                if aggregate_only:
                    raise RuntimeError(f"Missing signed CP11 propagation shard: {shard_path}")
                summary, failures, states, events = simulate_model_combination(
                    config=work_config,
                    targets=targets,
                    scenario=scenario,
                    ap_id=ap_id,
                    scenario_index=scenario_index,
                    availability_seed=availability_seed,
                    rss_seed=rss_seed,
                    rtt_seed=rtt_seed,
                    availability_seed_index=seeds.index(availability_seed),
                    rss_seed_index=seeds.index(rss_seed),
                    rtt_seed_index=seeds.index(rtt_seed),
                    prepared=prepared,
                    frozen_rps=frozen_rps,
                    measured_original_rmse=measured_rmse,
                    joint_predictions=joint_predictions,
                    magnitude_predictions=magnitude_predictions,
                    frozen_positioning=frozen_positioning,
                )
                if diagnostic_repetitions is None:
                    shard_dir.mkdir(parents=True, exist_ok=True)
                    save_json(
                        shard_path,
                        json_compatible(
                            {
                                "identity": expected_identity,
                                "summary": summary,
                                "failures": failures,
                                "states": states,
                                "events": events,
                            }
                        ),
                    )
            else:
                summary = cached["summary"]
                failures = cached["failures"]
                states = cached["states"]
                events = cached["events"]
            combination_rows.append(summary)
            failure_rows.extend(failures)
            state_rows.extend(states)
            event_rows.extend(events)
            completed += 1
            if completed == 1 or completed % 10 == 0 or completed == total:
                worker_label = "" if worker_index is None else f" worker {worker_index}/{worker_count}"
                log(f"Propagation combinations{worker_label} {completed}/{total}")

    if worker_index is not None:
        save_json(
            OUTPUT_DIR / f"propagation_worker_{int(worker_index)}_of_{int(worker_count)}.json",
            {
                "worker_index": int(worker_index),
                "worker_count": int(worker_count),
                "n_assigned_combinations": int(total),
                "n_completed_combinations": int(completed),
                "frozen_protocol_sha256": protocol_hash,
                "status": "complete",
            },
        )
        return

    per_combination = pd.DataFrame(combination_rows)
    failures = pd.DataFrame(failure_rows)
    states = pd.DataFrame(state_rows)
    events = pd.DataFrame(event_rows)
    output_root.mkdir(parents=True, exist_ok=True)
    per_combination.to_csv(output_root / "propagation_per_model_combination.csv", index=False)
    failures.to_csv(output_root / "propagation_positioning_failures_by_RP.csv", index=False)
    states.to_csv(output_root / "propagation_joint_state_frequencies.csv", index=False)
    events.to_csv(output_root / "propagation_magnitude_event_counts.csv", index=False)
    if diagnostic_repetitions is None:
        scenario_summary = propagation_summary(per_combination)
        decisions = load_json(
            PROJECT_ROOT / config["source_protocol"]["cp8_frozen_decisions"]
        )["decisions"]
        fixed_link = pd.DataFrame(
            [
                {
                    "scenario": row["scenario"],
                    "fixed_link_candidate_minus_twin_origin_RMSE_m": row[
                        "candidate_minus_twin_origin_RMSE_m"
                    ],
                }
                for row in decisions
                if row["validation_decision"] == "validation_selected_virtual_relocation"
            ]
        )
        scenario_summary = scenario_summary.merge(
            fixed_link, on="scenario", how="left", validate="one_to_one"
        )
        scenario_summary.to_csv(OUTPUT_DIR / "propagation_scenario_summary.csv", index=False)


# ============================================================
# Section 5 - Final audit and command-line entry point
# ============================================================

def final_manifest(config: dict[str, Any], started: float) -> None:
    required_outputs = [
        "frozen_protocol.json",
        "joint_state_support.csv",
        "joint_state_identity_counts.csv",
        "conditional_magnitude_identity_targets.csv",
        "joint_availability_validation_predictions.csv",
        "conditional_magnitude_validation_predictions.csv",
        "heldout_AP_model_metrics.csv",
        "training_history.csv",
        "validation_metrics_by_scenario.csv",
        "validation_metrics_scenario_macro.csv",
        "validation_gate.json",
        "propagation_joint_probabilities.csv",
        "propagation_conditional_magnitudes.csv",
        "measured_original_positioning.csv",
        "measured_original_metrics.csv",
        "predicted_availability_changes.csv",
        "propagation_per_model_combination.csv",
        "propagation_positioning_failures_by_RP.csv",
        "propagation_joint_state_frequencies.csv",
        "propagation_magnitude_event_counts.csv",
        "propagation_scenario_summary.csv",
    ]
    paths = [OUTPUT_DIR / name for name in required_outputs]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise RuntimeError(f"CP11 final outputs are incomplete: {missing}")
    combinations = pd.read_csv(OUTPUT_DIR / "propagation_per_model_combination.csv")
    expected = len(config["frozen_relocations"]) * 125
    if len(combinations) != expected:
        raise RuntimeError(f"Expected {expected} propagation combinations, found {len(combinations)}")
    repetitions = int(config["monte_carlo"]["fixed_repetitions_per_scenario_and_model_combination"])
    if not combinations["n_fixed_repetitions"].astype(int).eq(repetitions).all():
        raise RuntimeError("A CP11 propagation cell used the wrong repetition count")
    largest_half_width = float(combinations["primary_95pct_Monte_Carlo_half_width"].max())
    if largest_half_width > float(config["monte_carlo"]["maximum_worst_case_half_width"]) + 1e-12:
        raise RuntimeError("Observed CP11 Monte Carlo half-width exceeds the frozen worst-case limit")
    manifest = {
        "checkpoint": "11",
        "status": "complete",
        "elapsed_minutes": float((time.perf_counter() - started) / 60.0),
        "n_joint_models": int(len(config["heldout_protocol"]["seeds"]) * 34),
        "n_conditional_magnitude_models": int(len(config["heldout_protocol"]["seeds"]) * 34 * 2),
        "n_propagation_model_combinations": int(len(combinations)),
        "fixed_repetitions_per_combination": repetitions,
        "total_Monte_Carlo_repetitions": int(len(combinations) * repetitions),
        "largest_observed_primary_half_width": largest_half_width,
        "output_sha256": {path.name: sha256(path) for path in paths},
        "software": software_versions(),
        "official_test_artifacts_accessed": False,
        "saved_official_test_predictions_accessed": False,
        "AP_or_candidate_reselection_performed": False,
        "positioning_retuning_performed": False,
    }
    save_json(OUTPUT_DIR / "run_manifest.json", manifest)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["preflight", "smoke", "models", "propagation", "full"],
        required=True,
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--worker-index", type=int)
    parser.add_argument("--worker-count", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_json(CONFIG_PATH)
    started = time.perf_counter()
    if args.mode == "preflight":
        targets, protocol = freeze_protocol(config)
        log(
            "Preflight frozen: "
            f"{protocol['n_active_coordinate_APs']} APs, "
            f"states={protocol['supported_joint_state_codes']}"
        )
        return

    verify_frozen_protocol(config)
    cp10 = load_json(PROJECT_ROOT / config["source_protocol"]["cp10_config"])
    targets = reconstruct_cp11_targets(REFERENCE_REPO, cp10)
    if args.mode == "smoke":
        gate = train_and_validate(targets, config, smoke=True, resume=False)
        if not gate["all_gates_passed"]:
            log("Diagnostic model gate is not used as a scientific result")
        # Diagnostic propagation uses already completed full models only when
        # present; model smoke alone remains sufficient before first training.
        log("Diagnostic smoke outputs saved under outputs/cp11/smoke")
        return
    if args.mode in {"models", "full"}:
        gate = train_and_validate(targets, config, smoke=False, resume=args.resume)
        log(f"Validation gates: {gate}")
        if not gate["all_gates_passed"]:
            log("STOP: prespecified validation gate failed; propagation not run")
            return
    if args.mode in {"propagation", "full"}:
        if args.prepare_only:
            joint, _ = prepare_propagation_predictions(targets, config)
            measured_original_controls(config)
            availability_change_summary(joint).to_csv(
                OUTPUT_DIR / "predicted_availability_changes.csv", index=False
            )
            log("Deterministic propagation inputs prepared")
            return
        run_propagation(
            targets,
            config,
            worker_index=args.worker_index,
            worker_count=args.worker_count,
            aggregate_only=args.aggregate_only,
        )
        if args.worker_index is None:
            final_manifest(config, started)
            log("CP11 complete")


if __name__ == "__main__":
    main()
