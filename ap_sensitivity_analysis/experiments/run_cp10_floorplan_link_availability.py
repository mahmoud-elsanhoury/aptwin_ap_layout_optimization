# ============================================================
# experiments/run_cp10_floorplan_link_availability.py
# ------------------------------------------------------------
# Purpose:
# - Run the validation-only CP10 held-out-AP availability experiment.
# - Compare a constant prevalence baseline with the frozen structured ladder.
# - Evaluate the existing LAMS-only image representation as a secondary model.
#
# Scientific protocol:
# - Inputs are raw training scans plus frozen train/validation RP membership.
# - Official-test data and saved AP-Twin predictions are inaccessible.
# - Every run removes one scenario-scoped AP from fitting and early stopping.
# - Log loss is primary; no probabilities are thresholded.
# ============================================================

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import xgboost

# Standalone execution places ``experiments`` rather than the project root on
# sys.path. Add the owning project explicitly before importing CP10 helpers.
_IMPORT_ROOT = Path(__file__).resolve().parents[1]
if str(_IMPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(_IMPORT_ROOT))

from availability.link_availability import (
    FEATURES_FULL_WALL_CONTEXT,
    FEATURES_GEOMETRY,
    FEATURES_PATH_OBSTRUCTION,
    SEEDS,
    STRUCTURED_REPRESENTATIONS,
    add_identity_probability_scores,
    attach_lams_ids,
    build_lams_bank,
    fit_lams_availability_model,
    fit_structured_availability_model,
    identity_probability_metrics,
    reconstruct_availability,
    split_heldout_ap,
    training_prevalence,
    verify_feature_reproduction,
)


# ============================================================
# Section 1 — Paths and frozen configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_REPO = PROJECT_ROOT.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "cp10_floorplan_link_availability.json"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cp10"
PROTOCOL_PATH = OUTPUT_DIR / "frozen_protocol.json"
VECTOR_PATH = (
    REFERENCE_REPO
    / "floorplan_images"
    / "corrected"
    / "vector_floorplans_with_internal_walls.json"
)

PROTECTED_CODE_PATHS = {
    "config": CONFIG_PATH,
    "availability_helpers": PROJECT_ROOT / "availability" / "link_availability.py",
    "runner": Path(__file__).resolve(),
    "cp8a_feature_generator": PROJECT_ROOT / "positioning" / "relocation_compatible_validation.py",
    "reference_xgb_trainer": REFERENCE_REPO / "training" / "train_xgboost.py",
    "reference_lams_generator": REFERENCE_REPO / "floorplan_images" / "build_lams.py",
    "reference_lams_trainer": REFERENCE_REPO / "training" / "train_cnn_lams.py",
}

PREFIX = "cp10_availability"


def log(message: str) -> None:
    print(f"[{PREFIX}] {message}", flush=True)


def load_json(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_signature(payload: dict[str, Any]) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def verify_config(config: dict[str, Any]) -> None:
    """Require the specified availability protocol before any data access."""
    expected_scope = {
        "allowed_splits": ["train", "validation"],
        "official_test_access_allowed": False,
        "saved_prediction_access_allowed": False,
        "positioning_allowed": False,
        "relocation_allowed": False,
    }
    if config["scope"] != expected_scope:
        raise RuntimeError("CP10 scientific scope changed")
    if config["heldout_protocol"]["seeds"] != SEEDS:
        raise RuntimeError("CP10 fixed seed repetitions changed")
    expected_representations = {
        "prevalence": [],
        "geometry": FEATURES_GEOMETRY,
        "geometry_path_obstruction": FEATURES_PATH_OBSTRUCTION,
        "full_wall_context": FEATURES_FULL_WALL_CONTEXT,
    }
    if config["representations"] != expected_representations:
        raise RuntimeError("CP10 structured feature ladder/order changed")
    if config["targets"]["RSS"]["usable_rule"] != "finite_and_greater_than_minus_200_dBm":
        raise RuntimeError("CP10 RSS validity changed")
    if config["targets"]["RTT"]["usable_rule"] != "finite_and_strictly_positive_and_less_than_100000_mm":
        raise RuntimeError("CP10 RTT validity changed")
    parameters = config["structured_model"]
    expected_parameters = {
        "family": "XGBRegressor_with_binary_logistic_likelihood",
        "n_estimators": 700,
        "max_depth": 6,
        "learning_rate": 0.03,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "objective": "binary:logistic",
        "n_jobs": -1,
        "eval_metric": "logloss",
        "early_stopping_rounds": 30,
        "sample_weight": "n_total_binomial_trials",
    }
    if parameters != expected_parameters:
        raise RuntimeError("CP10 frozen XGBoost likelihood specification changed")
    if config["evaluation"]["primary_metric"] != "identity_macro_log_loss":
        raise RuntimeError("CP10 primary metric changed")
    if config["evaluation"]["probability_threshold"] is not None:
        raise RuntimeError("CP10 forbids an availability threshold")


def structured_xgb_parameters(config: dict[str, Any]) -> dict[str, Any]:
    source = config["structured_model"]
    keys = [
        "n_estimators",
        "max_depth",
        "learning_rate",
        "subsample",
        "colsample_bytree",
        "objective",
        "n_jobs",
        "eval_metric",
        "early_stopping_rounds",
    ]
    return {key: source[key] for key in keys}


def image_settings(config: dict[str, Any], modality: str) -> dict[str, Any]:
    image = config["image_representation"]
    branch = image[str(modality).upper()]
    return {
        "batch_size": int(image["batch_size"]),
        "learning_rate": float(image["learning_rate"]),
        "max_epochs": int(branch["max_epochs"]),
        "patience": int(branch["patience"]),
        "weight_decay": float(branch["weight_decay"]),
        "dropout": float(branch["dropout"]),
    }


# ============================================================
# Section 2 — Preflight and protocol freeze
# ============================================================

def build_preflight_payload(config: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Audit raw denominators, split isolation, features, and LAMS generation."""
    data = reconstruct_availability(REFERENCE_REPO, config)
    protected_hashes = {label: sha256_file(path) for label, path in PROTECTED_CODE_PATHS.items()}
    input_hashes = {str(path.relative_to(REFERENCE_REPO)): sha256_file(path) for path in data.input_paths}
    feature_differences = verify_feature_reproduction(data.identities, REFERENCE_REPO)

    train_keys = set(data.identities.loc[data.identities["partition"].eq("train"), "rp_key"])
    validation_keys = set(data.identities.loc[data.identities["partition"].eq("validation"), "rp_key"])
    if train_keys.intersection(validation_keys):
        raise RuntimeError("CP10 train/validation RP leakage detected")
    active = data.identities.loc[data.identities["coordinate_available"].astype(bool)]
    if active[FEATURES_FULL_WALL_CONTEXT].isna().any().any():
        raise RuntimeError("Relocation-generatable feature schema is incomplete")
    forbidden_features = {
        "AP_id_raw",
        "RSS_dBm",
        "RTT_m",
        "LOS_flag",
        "LOS_known",
        "empirical_availability",
    }
    for representation, features in STRUCTURED_REPRESENTATIONS.items():
        if forbidden_features.intersection(features):
            raise RuntimeError(f"Forbidden predictor in {representation}")
    if not set(FEATURES_GEOMETRY).issubset(FEATURES_PATH_OBSTRUCTION):
        raise RuntimeError("Geometry/path feature ladder is not nested")
    if not set(FEATURES_PATH_OBSTRUCTION).issubset(FEATURES_FULL_WALL_CONTEXT):
        raise RuntimeError("Path/full-wall feature ladder is not nested")

    bank, metadata = build_lams_bank(data.identities, VECTOR_PATH)
    if bank.shape != (len(metadata), 3, 40, 40) or not np.isfinite(bank).all():
        raise RuntimeError("Existing LAMS representation failed the arbitrary-coordinate audit")
    if len(metadata) != active.drop_duplicates(["scenario", "AP_id_raw", "rp_key"]).shape[0]:
        raise RuntimeError("LAMS population differs from the active CP10 identity population")

    denominator_summary = (
        data.identities.groupby(["scenario", "modality"], as_index=False)
        .agg(
            n_AP_RP_identities=("rp_key", "size"),
            min_repetitions=("n_total", "min"),
            max_repetitions=("n_total", "max"),
            total_repetitions=("n_total", "sum"),
            usable_repetitions=("n_success", "sum"),
            raw_sentinel_repetitions=("n_raw_no_measurement_sentinel", "sum"),
            finite_nonpositive_repetitions=("n_finite_nonpositive", "sum"),
            nonfinite_repetitions=("n_nonfinite", "sum"),
        )
    )
    protocol_basis = {
        "config": config,
        "protected_code_sha256": protected_hashes,
        "authorized_input_sha256": input_hashes,
        "feature_reproduction_max_abs_difference": feature_differences,
        "n_train_RPs": len(train_keys),
        "n_validation_RPs": len(validation_keys),
        "n_active_AP_RP_geometries": int(len(metadata)),
        "n_unavailable_APs": int(len(data.unavailable_aps)),
        "image_branch": {
            "status": "available_secondary_different_model_family",
            "bank_shape": list(bank.shape),
            "generator_inputs": ["scenario", "AP_x", "AP_y", "RX_x", "RX_y", "vector_floorplan"],
            "radio_or_AP_identity_input": False,
        },
    }
    protocol_basis["run_signature"] = stable_signature(protocol_basis)
    return data, {"protocol": protocol_basis, "denominator_summary": denominator_summary}


def run_preflight(config: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data, payload = build_preflight_payload(config)
    protocol = payload["protocol"]
    save_json(PROTOCOL_PATH, protocol)
    data.identities.to_csv(OUTPUT_DIR / "availability_identity_counts.csv", index=False)
    data.target_audit.to_csv(OUTPUT_DIR / "target_audit_by_scenario_ap_modality.csv", index=False)
    data.unavailable_aps.to_csv(OUTPUT_DIR / "unavailable_aps.csv", index=False)
    payload["denominator_summary"].to_csv(OUTPUT_DIR / "denominator_audit_by_scenario_modality.csv", index=False)
    save_json(OUTPUT_DIR / "image_branch_audit.json", protocol["image_branch"])
    log(f"Preflight passed and protocol frozen: {protocol['run_signature']}")


def load_frozen_state(config: dict[str, Any]):
    if not PROTOCOL_PATH.is_file():
        raise FileNotFoundError("Run CP10 preflight before smoke/full training")
    data, payload = build_preflight_payload(config)
    observed = payload["protocol"]
    frozen = load_json(PROTOCOL_PATH)
    if observed["run_signature"] != frozen.get("run_signature"):
        raise RuntimeError("CP10 protected inputs/code differ from the frozen preflight")
    return data, frozen


# ============================================================
# Section 3 — Resumable held-out runs
# ============================================================

def _run_stem(scenario: str, ap_id: int, modality: str, representation: str, seed: int) -> str:
    return f"{scenario}_AP{int(ap_id)}_{str(modality).lower()}_{representation}_seed{int(seed)}"


def _save_scored_shard(
    scored: pd.DataFrame,
    *,
    scenario: str,
    ap_id: int,
    modality: str,
    representation: str,
    model_family: str,
    seed: int,
    training_prevalence_value: float,
    shard_dir: Path,
    signature: str,
    metadata: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    output = scored.copy()
    output.insert(0, "model_family", model_family)
    output.insert(0, "representation", representation)
    output.insert(0, "seed", int(seed))
    output.insert(0, "heldout_AP_id", int(ap_id))
    output["training_prevalence"] = float(training_prevalence_value)
    metrics = {
        "scenario": scenario,
        "heldout_AP_id": int(ap_id),
        "modality": modality,
        "representation": representation,
        "model_family": model_family,
        "seed": int(seed),
        "training_prevalence": float(training_prevalence_value),
        **identity_probability_metrics(output),
    }
    stem = _run_stem(scenario, ap_id, modality, representation, seed)
    output.to_csv(shard_dir / f"{stem}_predictions.csv", index=False)
    save_json(
        shard_dir / f"{stem}_metadata.json",
        {"run_signature": signature, **metadata, "metrics": metrics},
    )
    return output, metrics


def run_structured_shard(
    fitting: pd.DataFrame,
    early: pd.DataFrame,
    evaluation: pd.DataFrame,
    *,
    scenario: str,
    ap_id: int,
    modality: str,
    representation: str,
    features: list[str],
    seed: int,
    config: dict[str, Any],
    output_dir: Path,
    signature: str,
    resume: bool,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    shard_dir = output_dir / "run_shards"
    model_dir = output_dir / "models" / "xgboost"
    shard_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    stem = _run_stem(scenario, ap_id, modality, representation, seed)
    prediction_path = shard_dir / f"{stem}_predictions.csv"
    metadata_path = shard_dir / f"{stem}_metadata.json"
    history_path = shard_dir / f"{stem}_history.csv"
    model_path = model_dir / f"{stem}_best.ubj"
    if resume and all(path.is_file() for path in [prediction_path, metadata_path, history_path, model_path]):
        metadata = load_json(metadata_path)
        if metadata.get("run_signature") != signature:
            raise RuntimeError(f"Incompatible CP10 shard: {metadata_path}")
        return pd.read_csv(prediction_path), metadata["metrics"], pd.read_csv(history_path)

    prevalence = training_prevalence(fitting)
    fitted = fit_structured_availability_model(
        fitting,
        early,
        evaluation,
        features=features,
        parameters=structured_xgb_parameters(config),
        seed=seed,
    )
    history = pd.DataFrame(
        {
            "iteration": np.arange(len(fitted.validation_log_loss_history), dtype=int),
            "validation_log_loss": fitted.validation_log_loss_history,
        }
    )
    history.insert(0, "seed", int(seed))
    history.insert(0, "representation", representation)
    history.insert(0, "modality", modality)
    history.insert(0, "heldout_AP_id", int(ap_id))
    history.insert(0, "scenario", scenario)
    history.to_csv(history_path, index=False)
    best_booster = fitted.model.get_booster()[: fitted.best_iteration + 1]
    best_booster.save_model(model_path)
    scored = add_identity_probability_scores(evaluation, fitted.probabilities)
    predictions, metrics = _save_scored_shard(
        scored,
        scenario=scenario,
        ap_id=ap_id,
        modality=modality,
        representation=representation,
        model_family="XGBoost",
        seed=seed,
        training_prevalence_value=prevalence,
        shard_dir=shard_dir,
        signature=signature,
        metadata={
            "features": features,
            "best_iteration": fitted.best_iteration,
            "stopping_iteration": fitted.stopping_iteration,
            "best_validation_log_loss": fitted.best_validation_log_loss,
            "n_fitting_identities": len(fitting),
            "n_early_stopping_identities": len(early),
            "n_evaluation_identities": len(evaluation),
            "best_model_path": str(model_path.relative_to(PROJECT_ROOT)),
        },
    )
    return predictions, metrics, history


def run_lams_shard(
    fitting: pd.DataFrame,
    early: pd.DataFrame,
    evaluation: pd.DataFrame,
    bank: np.ndarray,
    *,
    scenario: str,
    ap_id: int,
    modality: str,
    seed: int,
    config: dict[str, Any],
    output_dir: Path,
    signature: str,
    resume: bool,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    representation = "lams_image_distance"
    shard_dir = output_dir / "run_shards"
    model_dir = output_dir / "models" / "lams_cnn"
    shard_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    stem = _run_stem(scenario, ap_id, modality, representation, seed)
    prediction_path = shard_dir / f"{stem}_predictions.csv"
    metadata_path = shard_dir / f"{stem}_metadata.json"
    history_path = shard_dir / f"{stem}_history.csv"
    model_path = model_dir / f"{stem}_best.pt"
    if resume and all(path.is_file() for path in [prediction_path, metadata_path, history_path, model_path]):
        metadata = load_json(metadata_path)
        if metadata.get("run_signature") != signature:
            raise RuntimeError(f"Incompatible CP10 shard: {metadata_path}")
        return pd.read_csv(prediction_path), metadata["metrics"], pd.read_csv(history_path)

    prevalence = training_prevalence(fitting)
    fitted = fit_lams_availability_model(
        fitting,
        early,
        evaluation,
        bank,
        seed=seed,
        settings=image_settings(config, modality),
    )
    history = fitted.history.copy()
    history.insert(0, "seed", int(seed))
    history.insert(0, "representation", representation)
    history.insert(0, "modality", modality)
    history.insert(0, "heldout_AP_id", int(ap_id))
    history.insert(0, "scenario", scenario)
    history.to_csv(history_path, index=False)
    torch.save(fitted.model.state_dict(), model_path)
    scored = add_identity_probability_scores(evaluation, fitted.probabilities)
    predictions, metrics = _save_scored_shard(
        scored,
        scenario=scenario,
        ap_id=ap_id,
        modality=modality,
        representation=representation,
        model_family="LAMSOnlyCNN",
        seed=seed,
        training_prevalence_value=prevalence,
        shard_dir=shard_dir,
        signature=signature,
        metadata={
            "best_epoch": fitted.best_epoch,
            "stopping_epoch": fitted.stopping_epoch,
            "best_validation_log_loss": fitted.best_validation_log_loss,
            "distance_scaler_mean": fitted.distance_mean,
            "distance_scaler_scale": fitted.distance_scale,
            "n_fitting_identities": len(fitting),
            "n_early_stopping_identities": len(early),
            "n_evaluation_identities": len(evaluation),
            "best_model_path": str(model_path.relative_to(PROJECT_ROOT)),
        },
    )
    return predictions, metrics, history


def baseline_result(
    fitting: pd.DataFrame,
    evaluation: pd.DataFrame,
    *,
    scenario: str,
    ap_id: int,
    modality: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    prevalence = training_prevalence(fitting)
    scored = add_identity_probability_scores(
        evaluation,
        np.full(len(evaluation), prevalence, dtype=float),
    )
    scored.insert(0, "model_family", "ConstantPrevalence")
    scored.insert(0, "representation", "prevalence")
    scored.insert(0, "seed", -1)
    scored.insert(0, "heldout_AP_id", int(ap_id))
    scored["training_prevalence"] = prevalence
    metrics = {
        "scenario": scenario,
        "heldout_AP_id": int(ap_id),
        "modality": modality,
        "representation": "prevalence",
        "model_family": "ConstantPrevalence",
        "seed": -1,
        "training_prevalence": prevalence,
        **identity_probability_metrics(scored),
    }
    return scored, metrics


# ============================================================
# Section 4 — Aggregation and fixed representation assessment
# ============================================================

METRIC_COLUMNS = [
    "log_loss",
    "brier_score",
    "calibration_in_the_large",
    "mean_predicted_availability",
    "mean_observed_availability",
]


def summarize_multiseed(metrics: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for key, group in metrics.groupby(group_columns, sort=True, dropna=False):
        key_values = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_columns, key_values))
        row["n_seeds"] = int(group["seed"].nunique())
        row["seeds"] = ",".join(str(int(value)) for value in sorted(group["seed"].unique()))
        for metric in METRIC_COLUMNS:
            values = group[metric].to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=0))
        row["n_AP_RP_identities"] = int(group["n_AP_RP_identities"].iloc[0])
        row["n_total_repetitions"] = int(group["n_total_repetitions"].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_scenario_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    groups = ["scenario", "modality", "representation", "model_family", "seed"]
    for key, group in predictions.groupby(groups, sort=True):
        row = dict(zip(groups, key))
        rows.append({**row, **identity_probability_metrics(group)})
    return pd.DataFrame(rows)


def aggregate_scenario_macro(scenario_metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    groups = ["modality", "representation", "model_family", "seed"]
    for key, group in scenario_metrics.groupby(groups, sort=True):
        row = dict(zip(groups, key))
        row["n_scenarios"] = int(group["scenario"].nunique())
        for metric in METRIC_COLUMNS:
            row[metric] = float(group[metric].mean())
        row["n_AP_RP_identities"] = int(group["n_AP_RP_identities"].sum())
        row["n_total_repetitions"] = int(group["n_total_repetitions"].sum())
        row["n_success_repetitions"] = int(group["n_success_repetitions"].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def structured_representation_assessment(
    scenario_macro_multiseed: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    order = config["evaluation"]["structured_comparison_order"]
    structured = scenario_macro_multiseed.loc[
        scenario_macro_multiseed["representation"].isin(order)
    ].copy()
    structured["ladder_order"] = structured["representation"].map({name: index for index, name in enumerate(order)})
    structured = structured.sort_values(["modality", "ladder_order"]).reset_index(drop=True)
    structured["previous_representation"] = structured.groupby("modality")["representation"].shift(1)
    structured["log_loss_improvement_vs_previous"] = -structured.groupby("modality")[
        "log_loss_mean"
    ].diff()

    choices: list[dict[str, Any]] = []
    for modality, group in structured.groupby("modality", sort=True):
        minimum = float(group["log_loss_mean"].min())
        winners = group.loc[group["log_loss_mean"].eq(minimum), "representation"].tolist()
        choices.append(
            {
                "modality": modality,
                "choice_defined": len(winners) == 1,
                "selected_representation": winners[0] if len(winners) == 1 else "",
                "tied_minimum_representations": "|".join(winners),
                "selection_metric": "multi_seed_mean_scenario_macro_log_loss",
                "minimum_log_loss": minimum,
            }
        )

    image = scenario_macro_multiseed.loc[
        scenario_macro_multiseed["representation"].eq("lams_image_distance")
    ].copy()
    best_structured = (
        structured.sort_values(["modality", "log_loss_mean"])
        .groupby("modality", as_index=False)
        .first()[["modality", "representation", "log_loss_mean"]]
        .rename(
            columns={
                "representation": "best_structured_representation",
                "log_loss_mean": "best_structured_log_loss_mean",
            }
        )
    )
    image = image.merge(best_structured, on="modality", how="left", validate="one_to_one")
    image["log_loss_improvement_vs_best_structured"] = (
        image["best_structured_log_loss_mean"] - image["log_loss_mean"]
    )
    image["comparison_scope"] = "secondary_different_model_family_not_pure_feature_ablation"
    return structured, pd.DataFrame(choices), image


def verify_equal_evaluation_identities(predictions: pd.DataFrame) -> None:
    """Require every representation/seed to evaluate the same held-out identities."""
    key_columns = ["scenario", "heldout_AP_id", "modality"]
    identity_columns = ["scenario", "AP_id_raw", "rp_key", "modality"]
    for _, group in predictions.groupby(key_columns, sort=True):
        expected: set[tuple[Any, ...]] | None = None
        for _, run in group.groupby(["representation", "seed"], sort=True):
            identities = set(map(tuple, run[identity_columns].itertuples(index=False, name=None)))
            if expected is None:
                expected = identities
            elif identities != expected:
                raise RuntimeError("Representation comparison uses unequal AP-RP identities")


# ============================================================
# Section 5 — Smoke and full experiment
# ============================================================

def run_experiment(config: dict[str, Any], *, smoke: bool, resume: bool) -> None:
    data, protocol = load_frozen_state(config)
    signature = str(protocol["run_signature"])
    output_dir = OUTPUT_DIR / "smoke" if smoke else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    bank, metadata = build_lams_bank(data.identities, VECTOR_PATH)
    identities = attach_lams_ids(data.identities, metadata)
    inventory = (
        identities.loc[
            identities["coordinate_available"].astype(bool)
            & identities["partition"].eq("validation"),
            ["scenario", "AP_id_raw"],
        ]
        .drop_duplicates()
        .sort_values(["scenario", "AP_id_raw"])
        .reset_index(drop=True)
    )
    if smoke:
        inventory = inventory.loc[
            inventory["scenario"].eq("office") & inventory["AP_id_raw"].astype(int).eq(1)
        ].reset_index(drop=True)
        seeds = [11]
        log("Starting diagnostic one-AP/one-seed smoke run; outputs are non-scientific")
    else:
        seeds = list(SEEDS)
        log(f"Starting full frozen run for {len(inventory)} scenario-scoped APs")

    all_predictions: list[pd.DataFrame] = []
    all_metrics: list[dict[str, Any]] = []
    all_histories: list[pd.DataFrame] = []
    training_rows: list[dict[str, Any]] = []
    total_model_runs = len(inventory) * 2 * len(seeds) * (len(STRUCTURED_REPRESENTATIONS) + 1)
    completed_model_runs = 0
    start = time.time()

    for inventory_row in inventory.itertuples(index=False):
        scenario = str(inventory_row.scenario)
        ap_id = int(inventory_row.AP_id_raw)
        for modality in ["RSS", "RTT"]:
            fitting, early, evaluation = split_heldout_ap(identities, scenario, ap_id, modality)
            baseline_predictions, baseline_metrics = baseline_result(
                fitting,
                evaluation,
                scenario=scenario,
                ap_id=ap_id,
                modality=modality,
            )
            all_predictions.append(baseline_predictions)
            all_metrics.append(baseline_metrics)
            for seed in seeds:
                for representation, features in STRUCTURED_REPRESENTATIONS.items():
                    predictions, metrics, history = run_structured_shard(
                        fitting,
                        early,
                        evaluation,
                        scenario=scenario,
                        ap_id=ap_id,
                        modality=modality,
                        representation=representation,
                        features=features,
                        seed=seed,
                        config=config,
                        output_dir=output_dir,
                        signature=signature,
                        resume=resume,
                    )
                    all_predictions.append(predictions)
                    all_metrics.append(metrics)
                    all_histories.append(history)
                    training_rows.append(
                        {
                            "scenario": scenario,
                            "heldout_AP_id": ap_id,
                            "modality": modality,
                            "representation": representation,
                            "model_family": "XGBoost",
                            "seed": seed,
                            "status": "complete",
                        }
                    )
                    completed_model_runs += 1
                    if completed_model_runs % 10 == 0 or completed_model_runs == total_model_runs:
                        elapsed = (time.time() - start) / 60.0
                        log(f"Completed {completed_model_runs}/{total_model_runs} model runs in {elapsed:.1f} min")
                predictions, metrics, history = run_lams_shard(
                    fitting,
                    early,
                    evaluation,
                    bank,
                    scenario=scenario,
                    ap_id=ap_id,
                    modality=modality,
                    seed=seed,
                    config=config,
                    output_dir=output_dir,
                    signature=signature,
                    resume=resume,
                )
                all_predictions.append(predictions)
                all_metrics.append(metrics)
                all_histories.append(history)
                training_rows.append(
                    {
                        "scenario": scenario,
                        "heldout_AP_id": ap_id,
                        "modality": modality,
                        "representation": "lams_image_distance",
                        "model_family": "LAMSOnlyCNN",
                        "seed": seed,
                        "status": "complete",
                    }
                )
                completed_model_runs += 1

    predictions = pd.concat(all_predictions, ignore_index=True)
    metrics = pd.DataFrame(all_metrics)
    histories = pd.concat(all_histories, ignore_index=True)
    verify_equal_evaluation_identities(predictions)
    predictions.to_csv(output_dir / "heldout_ap_probability_predictions.csv", index=False)
    metrics.to_csv(output_dir / "heldout_ap_metrics_per_seed.csv", index=False)
    histories.to_csv(output_dir / "training_history.csv", index=False)
    pd.DataFrame(training_rows).to_csv(output_dir / "training_runs.csv", index=False)

    heldout_summary = summarize_multiseed(
        metrics,
        ["scenario", "heldout_AP_id", "modality", "representation", "model_family"],
    )
    heldout_summary.to_csv(output_dir / "heldout_ap_metrics_multiseed.csv", index=False)
    scenario_metrics = aggregate_scenario_metrics(predictions)
    scenario_metrics.to_csv(output_dir / "scenario_metrics_per_seed.csv", index=False)
    scenario_summary = summarize_multiseed(
        scenario_metrics,
        ["scenario", "modality", "representation", "model_family"],
    )
    scenario_summary.to_csv(output_dir / "scenario_metrics_multiseed.csv", index=False)
    scenario_macro = aggregate_scenario_macro(scenario_metrics)
    scenario_macro.to_csv(output_dir / "scenario_macro_metrics_per_seed.csv", index=False)
    scenario_macro_summary = summarize_multiseed(
        scenario_macro,
        ["modality", "representation", "model_family"],
    )
    scenario_macro_summary.to_csv(output_dir / "scenario_macro_metrics_multiseed.csv", index=False)
    structured, choices, image = structured_representation_assessment(
        scenario_macro_summary,
        config,
    )
    structured.to_csv(output_dir / "structured_representation_comparison.csv", index=False)
    choices.to_csv(output_dir / "validation_representation_choices.csv", index=False)
    image.to_csv(output_dir / "image_representation_comparison.csv", index=False)
    manifest = {
        "checkpoint": "10",
        "status": "diagnostic_smoke_only" if smoke else "complete",
        "run_signature": signature,
        "fixed_seeds": seeds,
        "n_scenario_scoped_APs": int(len(inventory)),
        "n_model_runs": int(completed_model_runs),
        "n_probability_rows": int(len(predictions)),
        "official_test_accessed": False,
        "saved_AP_Twin_predictions_accessed": False,
        "positioning_performed": False,
        "elapsed_minutes": (time.time() - start) / 60.0,
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "torch": torch.__version__,
            "torch_device": "cuda" if torch.cuda.is_available() else "cpu",
        },
    }
    save_json(output_dir / "run_manifest.json", manifest)
    log(f"{'Smoke' if smoke else 'Full'} run complete in {manifest['elapsed_minutes']:.1f} min")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CP10 link-availability validation")
    parser.add_argument("--mode", choices=["preflight", "smoke", "full"], required=True)
    parser.add_argument("--resume", action="store_true", help="Reuse compatible completed run shards")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_json(CONFIG_PATH)
    verify_config(config)
    if args.mode == "preflight":
        run_preflight(config)
    elif args.mode == "smoke":
        run_experiment(config, smoke=True, resume=args.resume)
    else:
        run_experiment(config, smoke=False, resume=args.resume)


if __name__ == "__main__":
    main()
