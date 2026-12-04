# ============================================================
# availability/link_aware_relocation.py
# ------------------------------------------------------------
# Purpose:
# - Reconstruct paired RSS/RTT usability states and modality-specific
#   conditional geometry targets from the original repeated scans.
# - Fit held-out-AP grouped-multinomial availability models.
# - Support exact, reproducible link-aware propagation through the frozen CP1
#   hybrid positioning estimator.
#
# Scientific protocol:
# - Only training/validation assets are readable.
# - Four joint states are retained; a state may receive deterministic zero
#   probability only when it is absent from the complete authorized raw data.
# - Conditional magnitude targets use every usable repetition of their own
#   modality, irrespective of the other modality.
# - No smoothing, clipping, imputation, class balancing, or failure penalty is
#   applied.
# ============================================================

"""Scientific helpers for the CP11 link-aware relocation stress test."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import xlogy
from xgboost import XGBClassifier, XGBRegressor

from availability.link_availability import (
    FEATURES_FULL_WALL_CONTEXT,
    SEEDS,
    classify_measurements,
    ensure_cp10_input_path,
    find_measurement_columns,
    find_xy_columns,
    make_rp_keys,
    reconstruct_availability,
)
from planning.relocation_robustness import (
    FastRSSState,
    estimate_rss_batch,
    fuse_hybrid_batch,
)
from positioning.data_preparation import (
    RSS_SENTINEL_DBM,
    RTT_SENTINEL_MM,
)
from positioning.rtt_multilateration import solve_multilateration


JOINT_STATE_CODES = (0, 1, 2, 3)
JOINT_STATE_NAMES = {
    0: "neither",
    1: "RSS_only",
    2: "RTT_only",
    3: "both",
}
JOINT_STATE_COUNT_COLUMNS = {
    0: "n_neither",
    1: "n_RSS_only",
    2: "n_RTT_only",
    3: "n_both",
}


@dataclass(frozen=True)
class CP11Targets:
    """Paired-state counts and conditional magnitude targets."""

    joint: pd.DataFrame
    magnitude: pd.DataFrame
    state_support: pd.DataFrame
    unavailable_aps: pd.DataFrame
    input_paths: tuple[Path, ...]


@dataclass(frozen=True)
class FittedJointAvailability:
    model: XGBClassifier
    probabilities: np.ndarray
    supported_state_codes: tuple[int, ...]
    validation_history: list[float]
    best_iteration: int
    stopping_iteration: int
    best_validation_log_loss: float


@dataclass(frozen=True)
class FittedConditionalMagnitude:
    model: XGBRegressor
    predictions: np.ndarray
    validation_history: list[float]
    best_iteration: int
    stopping_iteration: int
    best_validation_rmse: float


@dataclass(frozen=True)
class ToggleRTTState:
    """Frozen RTT solutions with the synthesized AP absent or usable."""

    query_rp_keys: tuple[str, ...]
    absent_estimates_m: np.ndarray
    absent_success: np.ndarray
    present_estimates_m: np.ndarray
    present_success: np.ndarray
    prediction_valid: np.ndarray


# ============================================================
# Section 1 - Raw paired-state and conditional-target reconstruction
# ============================================================

def ensure_cp11_input_path(path: Path) -> Path:
    """Apply the CP10 guard and explicitly reject official-test naming."""
    resolved = ensure_cp10_input_path(path)
    if "official" in resolved.name.lower() and "test" in resolved.name.lower():
        raise RuntimeError(f"CP11 forbids official-test input: {resolved}")
    return resolved


def _identity_skeleton(availability_identities: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "scenario",
        "AP_id_raw",
        "rp_key",
        "partition",
        "RX_x",
        "RX_y",
        "AP_x",
        "AP_y",
        "coordinate_available",
        *FEATURES_FULL_WALL_CONTEXT,
    ]
    columns = list(dict.fromkeys(columns))
    skeleton = availability_identities.loc[
        availability_identities["modality"].eq("RSS"), columns
    ].copy()
    if skeleton.duplicated(["scenario", "AP_id_raw", "rp_key"]).any():
        raise RuntimeError("Duplicate CP11 identity skeleton")
    return skeleton


def _aggregate_paired_ap(
    base: pd.DataFrame,
    rss_values: pd.Series,
    rtt_values: pd.Series,
    *,
    scenario: str,
    ap_id: int,
) -> pd.DataFrame:
    rss_numeric = pd.to_numeric(rss_values, errors="coerce").to_numpy(dtype=float)
    rtt_numeric = pd.to_numeric(rtt_values, errors="coerce").to_numpy(dtype=float)
    rss_usable = classify_measurements(rss_values, "RSS")["usable"].to_numpy(dtype=bool)
    rtt_usable = classify_measurements(rtt_values, "RTT")["usable"].to_numpy(dtype=bool)
    state = rss_usable.astype(np.int8) + 2 * rtt_usable.astype(np.int8)

    work = base.reset_index(drop=True).copy()
    for code, column in JOINT_STATE_COUNT_COLUMNS.items():
        work[column] = state == int(code)
    work["RSS_usable"] = rss_usable
    work["RTT_usable"] = rtt_usable
    work["RSS_conditional_value"] = np.where(rss_usable, rss_numeric, np.nan)
    work["RTT_conditional_value"] = np.where(rtt_usable, rtt_numeric / 1000.0, np.nan)

    aggregation: dict[str, tuple[str, str]] = {
        "n_total": ("n_neither", "size"),
        "n_RSS_usable": ("RSS_usable", "sum"),
        "n_RTT_usable": ("RTT_usable", "sum"),
        "RSS_conditional_target": ("RSS_conditional_value", "mean"),
        "RTT_conditional_target": ("RTT_conditional_value", "mean"),
    }
    for column in JOINT_STATE_COUNT_COLUMNS.values():
        aggregation[column] = (column, "sum")
    grouped = (
        work.groupby(["rp_key", "RX_x", "RX_y"], as_index=False, sort=True)
        .agg(**aggregation)
    )
    grouped.insert(0, "AP_id_raw", int(ap_id))
    grouped.insert(0, "scenario", str(scenario))
    state_sum = grouped[list(JOINT_STATE_COUNT_COLUMNS.values())].sum(axis=1)
    if not state_sum.equals(grouped["n_total"]):
        raise RuntimeError(f"Joint-state denominator does not close for {scenario}/AP{ap_id}")
    if not grouped["n_RSS_usable"].equals(grouped["n_RSS_only"] + grouped["n_both"]):
        raise RuntimeError("RSS joint-state marginal does not close")
    if not grouped["n_RTT_usable"].equals(grouped["n_RTT_only"] + grouped["n_both"]):
        raise RuntimeError("RTT joint-state marginal does not close")
    return grouped


def reconstruct_cp11_targets(reference_repo: Path, config: dict[str, Any]) -> CP11Targets:
    """Reconstruct paired states and modality-specific conditional means."""
    reference_repo = Path(reference_repo).resolve()
    cp10 = reconstruct_availability(reference_repo, config)
    skeleton = _identity_skeleton(cp10.identities)
    paired_frames: list[pd.DataFrame] = []
    raw_paths: list[Path] = []

    for scenario, relative in config["raw_sources"].items():
        path = ensure_cp11_input_path(reference_repo / relative)
        raw = pd.read_csv(path, low_memory=False)
        raw_paths.append(path)
        x_column, y_column = find_xy_columns(raw)
        rtt_columns, rss_columns = find_measurement_columns(raw)
        ap_ids = sorted(set(rtt_columns).intersection(rss_columns))
        base = pd.DataFrame(
            {
                "RX_x": pd.to_numeric(raw[x_column], errors="raise").astype(float),
                "RX_y": pd.to_numeric(raw[y_column], errors="raise").astype(float),
            }
        )
        base["rp_key"] = make_rp_keys(scenario, base["RX_x"], base["RX_y"])
        for ap_id in ap_ids:
            paired_frames.append(
                _aggregate_paired_ap(
                    base,
                    raw[rss_columns[ap_id]],
                    raw[rtt_columns[ap_id]],
                    scenario=scenario,
                    ap_id=ap_id,
                )
            )

    paired = pd.concat(paired_frames, ignore_index=True)
    paired = paired.merge(
        skeleton,
        on=["scenario", "AP_id_raw", "rp_key", "RX_x", "RX_y"],
        how="left",
        validate="one_to_one",
    )
    if paired["partition"].isna().any():
        raise RuntimeError("CP11 raw identities are not fully assigned to train/validation")

    # Independently reproduce the CP10 marginal counts. This protects against
    # any RSS/RTT column misalignment in the new paired reconstruction.
    for modality, success_column in [("RSS", "n_RSS_usable"), ("RTT", "n_RTT_usable")]:
        expected = cp10.identities.loc[
            cp10.identities["modality"].eq(modality),
            ["scenario", "AP_id_raw", "rp_key", "n_total", "n_success"],
        ]
        observed = paired[
            ["scenario", "AP_id_raw", "rp_key", "n_total", success_column]
        ].rename(columns={success_column: "n_success"})
        merged = expected.merge(
            observed,
            on=["scenario", "AP_id_raw", "rp_key"],
            suffixes=("_expected", "_observed"),
            validate="one_to_one",
        )
        if len(merged) != len(expected):
            raise RuntimeError(f"CP11 {modality} marginal identity mismatch")
        for column in ["n_total", "n_success"]:
            if not merged[f"{column}_expected"].equals(merged[f"{column}_observed"]):
                raise RuntimeError(f"CP11 {modality} marginal count mismatch: {column}")

    magnitude_frames: list[pd.DataFrame] = []
    common = [
        "scenario",
        "AP_id_raw",
        "rp_key",
        "partition",
        "RX_x",
        "RX_y",
        "AP_x",
        "AP_y",
        "coordinate_available",
        "n_total",
        *FEATURES_FULL_WALL_CONTEXT,
    ]
    common = list(dict.fromkeys(common))
    for modality in ["RSS", "RTT"]:
        n_column = f"n_{modality}_usable"
        target_column = f"{modality}_conditional_target"
        part = paired[common + [n_column, target_column]].copy()
        part.insert(3, "modality", modality)
        part = part.rename(
            columns={n_column: "n_usable", target_column: "conditional_target"}
        )
        part["target_observed"] = part["n_usable"].astype(int) > 0
        observed = part["target_observed"].astype(bool)
        if part.loc[observed, "conditional_target"].isna().any():
            raise RuntimeError(f"Observed {modality} conditional target is missing")
        if part.loc[~observed, "conditional_target"].notna().any():
            raise RuntimeError(f"Unobserved {modality} conditional target was fabricated")
        magnitude_frames.append(part)
    magnitude = pd.concat(magnitude_frames, ignore_index=True)

    support_rows = []
    for code, column in JOINT_STATE_COUNT_COLUMNS.items():
        support_rows.append(
            {
                "state_code": int(code),
                "state": JOINT_STATE_NAMES[code],
                "n_repetitions": int(paired[column].sum()),
                "n_AP_RP_identities_with_state": int((paired[column] > 0).sum()),
                "globally_supported": bool((paired[column] > 0).any()),
            }
        )
    support = pd.DataFrame(support_rows)
    paired = paired.sort_values(["scenario", "AP_id_raw", "rp_key"]).reset_index(drop=True)
    magnitude = magnitude.sort_values(
        ["scenario", "modality", "AP_id_raw", "rp_key"]
    ).reset_index(drop=True)
    return CP11Targets(
        joint=paired,
        magnitude=magnitude,
        state_support=support,
        unavailable_aps=cp10.unavailable_aps.copy(),
        input_paths=tuple(dict.fromkeys((*cp10.input_paths, *raw_paths))),
    )


# ============================================================
# Section 2 - Held-out splits and grouped likelihood models
# ============================================================

def heldout_joint_split(
    joint: pd.DataFrame,
    scenario: str,
    ap_id: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    active = joint.loc[joint["coordinate_available"].astype(bool)].copy()
    heldout = active["scenario"].eq(str(scenario)) & active["AP_id_raw"].astype(int).eq(int(ap_id))
    fitting = active.loc[active["partition"].eq("train") & ~heldout].reset_index(drop=True)
    early = active.loc[active["partition"].eq("validation") & ~heldout].reset_index(drop=True)
    evaluation = active.loc[active["partition"].eq("validation") & heldout].reset_index(drop=True)
    _verify_heldout_absence(fitting, early, scenario, ap_id)
    if fitting.empty or early.empty or evaluation.empty:
        raise ValueError(f"Unavailable joint held-out split: {scenario}/AP{ap_id}")
    return fitting, early, evaluation


def heldout_magnitude_split(
    magnitude: pd.DataFrame,
    scenario: str,
    ap_id: int,
    modality: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    active = magnitude.loc[
        magnitude["coordinate_available"].astype(bool)
        & magnitude["modality"].eq(str(modality).upper())
        & magnitude["target_observed"].astype(bool)
    ].copy()
    heldout = active["scenario"].eq(str(scenario)) & active["AP_id_raw"].astype(int).eq(int(ap_id))
    fitting = active.loc[active["partition"].eq("train") & ~heldout].reset_index(drop=True)
    early = active.loc[active["partition"].eq("validation") & ~heldout].reset_index(drop=True)
    evaluation = active.loc[active["partition"].eq("validation") & heldout].reset_index(drop=True)
    _verify_heldout_absence(fitting, early, scenario, ap_id)
    if fitting.empty or early.empty or evaluation.empty:
        raise ValueError(f"Unavailable magnitude held-out split: {scenario}/AP{ap_id}/{modality}")
    return fitting, early, evaluation


def _verify_heldout_absence(
    fitting: pd.DataFrame,
    early: pd.DataFrame,
    scenario: str,
    ap_id: int,
) -> None:
    for label, frame in [("fitting", fitting), ("early_stopping", early)]:
        leaked = frame["scenario"].eq(str(scenario)) & frame["AP_id_raw"].astype(int).eq(int(ap_id))
        if leaked.any():
            raise RuntimeError(f"Held-out AP leaked into {label}: {scenario}/AP{ap_id}")


def supported_state_codes(state_support: pd.DataFrame) -> tuple[int, ...]:
    supported = tuple(
        int(value)
        for value in state_support.loc[
            state_support["globally_supported"].astype(bool), "state_code"
        ].sort_values()
    )
    if len(supported) < 2:
        raise RuntimeError("Authorized raw data do not support a multiclass likelihood")
    return supported


def _expanded_grouped_multinomial(
    frame: pd.DataFrame,
    state_codes: tuple[int, ...],
    features: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    for local_class, state_code in enumerate(state_codes):
        count_column = JOINT_STATE_COUNT_COLUMNS[int(state_code)]
        positive = frame[count_column].astype(int) > 0
        if positive.any():
            x_parts.append(frame.loc[positive, features].to_numpy(dtype=np.float32))
            y_parts.append(np.full(int(positive.sum()), int(local_class), dtype=np.int32))
            w_parts.append(frame.loc[positive, count_column].to_numpy(dtype=np.float32))
    if not x_parts:
        raise RuntimeError("Grouped multinomial expansion is empty")
    x = np.vstack(x_parts)
    y = np.concatenate(y_parts)
    weights = np.concatenate(w_parts)
    if not np.isfinite(x).all() or not np.isfinite(weights).all() or (weights <= 0).any():
        raise RuntimeError("Invalid grouped multinomial model input")
    return x, y, weights


def set_model_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))


def fit_joint_availability_model(
    fitting: pd.DataFrame,
    early: pd.DataFrame,
    evaluation: pd.DataFrame,
    *,
    state_codes: tuple[int, ...],
    features: list[str],
    parameters: dict[str, Any],
    seed: int,
) -> FittedJointAvailability:
    """Fit the exact grouped categorical likelihood with raw count weights."""
    x_fit, y_fit, w_fit = _expanded_grouped_multinomial(fitting, state_codes, features)
    x_early, y_early, w_early = _expanded_grouped_multinomial(early, state_codes, features)
    x_evaluation = evaluation[features].to_numpy(dtype=np.float32)
    if not np.isfinite(x_evaluation).all():
        raise RuntimeError("Nonfinite joint-availability evaluation features")
    set_model_seed(seed)
    model_parameters = dict(parameters)
    model_parameters["num_class"] = int(len(state_codes))
    model_parameters["random_state"] = int(seed)
    model = XGBClassifier(**model_parameters)
    model.fit(
        x_fit,
        y_fit,
        sample_weight=w_fit,
        eval_set=[(x_early, y_early)],
        sample_weight_eval_set=[w_early],
        verbose=False,
    )
    history = [float(value) for value in model.evals_result()["validation_0"]["mlogloss"]]
    if not history:
        raise RuntimeError("Joint XGBoost produced no validation history")
    best_iteration = int(model.best_iteration)
    supported_probabilities = model.predict_proba(
        x_evaluation,
        iteration_range=(0, best_iteration + 1),
    ).astype(float)
    probabilities = np.zeros((len(evaluation), len(JOINT_STATE_CODES)), dtype=float)
    for local_class, state_code in enumerate(state_codes):
        probabilities[:, int(state_code)] = supported_probabilities[:, local_class]
    verify_joint_probabilities(probabilities)
    return FittedJointAvailability(
        model=model,
        probabilities=probabilities,
        supported_state_codes=tuple(state_codes),
        validation_history=history,
        best_iteration=best_iteration,
        stopping_iteration=len(history) - 1,
        best_validation_log_loss=float(history[best_iteration]),
    )


def fit_conditional_magnitude_model(
    fitting: pd.DataFrame,
    early: pd.DataFrame,
    evaluation: pd.DataFrame,
    *,
    features: list[str],
    parameters: dict[str, Any],
    seed: int,
) -> FittedConditionalMagnitude:
    """Fit the frozen unweighted geometry-level XGBoost regression path."""
    x_fit = fitting[features].to_numpy(dtype=np.float32)
    y_fit = fitting["conditional_target"].to_numpy(dtype=np.float32)
    x_early = early[features].to_numpy(dtype=np.float32)
    y_early = early["conditional_target"].to_numpy(dtype=np.float32)
    x_evaluation = evaluation[features].to_numpy(dtype=np.float32)
    for label, values in [
        ("x_fit", x_fit),
        ("y_fit", y_fit),
        ("x_early", x_early),
        ("y_early", y_early),
        ("x_evaluation", x_evaluation),
    ]:
        if not np.isfinite(values).all():
            raise RuntimeError(f"Nonfinite conditional-magnitude input: {label}")
    set_model_seed(seed)
    model_parameters = dict(parameters)
    model_parameters["random_state"] = int(seed)
    model = XGBRegressor(**model_parameters)
    model.fit(x_fit, y_fit, eval_set=[(x_early, y_early)], verbose=False)
    history = [float(value) for value in model.evals_result()["validation_0"]["rmse"]]
    if not history:
        raise RuntimeError("Magnitude XGBoost produced no validation history")
    best_iteration = int(model.best_iteration)
    predictions = model.predict(
        x_evaluation,
        iteration_range=(0, best_iteration + 1),
    ).astype(float)
    return FittedConditionalMagnitude(
        model=model,
        predictions=predictions,
        validation_history=history,
        best_iteration=best_iteration,
        stopping_iteration=len(history) - 1,
        best_validation_rmse=float(history[best_iteration]),
    )


# ============================================================
# Section 3 - Validation scores and probability prediction
# ============================================================

def verify_joint_probabilities(probabilities: np.ndarray) -> None:
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError("Joint probabilities must have shape (n, 4)")
    if not np.isfinite(values).all() or (values < 0.0).any() or (values > 1.0).any():
        raise RuntimeError("Joint predictions are not finite probabilities")
    if not np.allclose(values.sum(axis=1), 1.0, rtol=0.0, atol=1e-6):
        raise RuntimeError("Joint probabilities are not normalized")


def joint_training_prevalence(fitting: pd.DataFrame) -> np.ndarray:
    counts = np.asarray(
        [fitting[JOINT_STATE_COUNT_COLUMNS[code]].sum() for code in JOINT_STATE_CODES],
        dtype=float,
    )
    if counts.sum() <= 0:
        raise ValueError("Joint prevalence denominator is empty")
    return counts / counts.sum()


def add_joint_probability_scores(
    evaluation: pd.DataFrame,
    probabilities: np.ndarray,
) -> pd.DataFrame:
    verify_joint_probabilities(probabilities)
    if len(evaluation) != len(probabilities):
        raise ValueError("Joint probability and evaluation row counts differ")
    output = evaluation[
        [
            "scenario",
            "AP_id_raw",
            "rp_key",
            "partition",
            "RX_x",
            "RX_y",
            "AP_x",
            "AP_y",
            "n_total",
            *JOINT_STATE_COUNT_COLUMNS.values(),
        ]
    ].copy()
    observed = output[list(JOINT_STATE_COUNT_COLUMNS.values())].to_numpy(dtype=float)
    observed = observed / output["n_total"].to_numpy(dtype=float)[:, None]
    output["identity_log_loss"] = -np.sum(xlogy(observed, probabilities), axis=1)
    for code in JOINT_STATE_CODES:
        output[f"p_{JOINT_STATE_NAMES[code]}"] = probabilities[:, code]
        output[f"observed_{JOINT_STATE_NAMES[code]}"] = observed[:, code]
    return output


def joint_probability_metrics(scored: pd.DataFrame) -> dict[str, float | int]:
    return {
        "log_loss": float(scored["identity_log_loss"].mean()),
        "n_AP_RP_identities": int(len(scored)),
        "n_total_repetitions": int(scored["n_total"].sum()),
        "probabilities_all_finite": bool(
            np.isfinite(scored[[f"p_{JOINT_STATE_NAMES[c]}" for c in JOINT_STATE_CODES]]).all().all()
        ),
    }


def conditional_magnitude_metrics(
    measured: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float | int]:
    truth = np.asarray(measured, dtype=float)
    estimate = np.asarray(predicted, dtype=float)
    finite = np.isfinite(estimate)
    errors = estimate[finite] - truth[finite]
    absolute = np.abs(errors)
    return {
        "RMSE": float(np.sqrt(np.mean(errors**2))) if len(errors) else np.nan,
        "MAE": float(np.mean(absolute)) if len(errors) else np.nan,
        "P95_absolute_error": float(np.percentile(absolute, 95)) if len(errors) else np.nan,
        "n_evaluated": int(len(errors)),
        "n_nonfinite_predictions": int((~finite).sum()),
    }


def predict_xgb_best_iteration(
    model: XGBClassifier | XGBRegressor,
    features: np.ndarray,
    *,
    best_iteration: int,
    state_codes: tuple[int, ...] | None = None,
) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise RuntimeError("Arbitrary-coordinate model features are nonfinite")
    if state_codes is None:
        return model.predict(
            matrix,
            iteration_range=(0, int(best_iteration) + 1),
        ).astype(float)
    supported = model.predict_proba(
        matrix,
        iteration_range=(0, int(best_iteration) + 1),
    ).astype(float)
    probabilities = np.zeros((len(matrix), 4), dtype=float)
    for local_class, state_code in enumerate(state_codes):
        probabilities[:, int(state_code)] = supported[:, local_class]
    verify_joint_probabilities(probabilities)
    return probabilities


# ============================================================
# Section 4 - Deterministic sampling and frozen positioning helpers
# ============================================================

def protocol_entropy(label: str) -> tuple[str, int]:
    digest = hashlib.sha256(str(label).encode("utf-8")).digest()
    return digest.hex(), int.from_bytes(digest[:16], byteorder="big", signed=False)


def cell_rngs(
    base_entropy: int,
    *,
    scenario_index: int,
    availability_seed_index: int,
    rss_seed_index: int,
    rtt_seed_index: int,
) -> tuple[np.random.Generator, np.random.Generator]:
    prefix = (
        int(scenario_index),
        int(availability_seed_index),
        int(rss_seed_index),
        int(rtt_seed_index),
    )
    reference = np.random.Generator(
        np.random.PCG64DXSM(np.random.SeedSequence(base_entropy, spawn_key=prefix + (0,)))
    )
    query = np.random.Generator(
        np.random.PCG64DXSM(np.random.SeedSequence(base_entropy, spawn_key=prefix + (1,)))
    )
    return reference, query


def sample_joint_states(probabilities: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
    """Inverse-CDF categorical draws without changing predicted probabilities."""
    probabilities = np.asarray(probabilities, dtype=float)
    verify_joint_probabilities(probabilities)
    draws = np.asarray(uniforms, dtype=float)
    if draws.ndim != 2 or draws.shape[1] != len(probabilities):
        raise ValueError("Uniform draws must have shape (repetitions, identities)")
    if not np.isfinite(draws).all() or (draws < 0.0).any() or (draws >= 1.0).any():
        raise ValueError("Categorical uniforms must lie in [0, 1)")
    cumulative = np.cumsum(probabilities, axis=1)
    local = (draws[:, :, None] >= cumulative[None, :, :-1]).sum(axis=2)
    return local.astype(np.int8)


def rss_usable_from_state(states: np.ndarray) -> np.ndarray:
    values = np.asarray(states, dtype=np.int8)
    return (values == 1) | (values == 3)


def rtt_usable_from_state(states: np.ndarray) -> np.ndarray:
    values = np.asarray(states, dtype=np.int8)
    return (values == 2) | (values == 3)


def rss_estimates_from_states(
    state: FastRSSState,
    reference_states: np.ndarray,
    query_states: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Use NaN draws to omit sampled-unavailable or invalid RSS values."""
    reference_usable = rss_usable_from_state(reference_states)
    query_usable = rss_usable_from_state(query_states)
    reference_prediction_valid = np.isfinite(state.reference_base_prediction) & (
        state.reference_base_prediction > RSS_SENTINEL_DBM
    )
    query_prediction_valid = np.isfinite(state.query_base_prediction) & (
        state.query_base_prediction > RSS_SENTINEL_DBM
    )
    reference_invalid_events = reference_usable & ~reference_prediction_valid[None, :]
    query_invalid_events = query_usable & ~query_prediction_valid[None, :]
    reference_draws = np.where(
        reference_usable & reference_prediction_valid[None, :], 0.0, np.nan
    )
    query_draws = np.where(query_usable & query_prediction_valid[None, :], 0.0, np.nan)
    estimates, success = estimate_rss_batch_stable_topk(
        state, reference_draws, query_draws
    )
    return estimates, success, reference_invalid_events, query_invalid_events


def estimate_rss_batch_stable_topk(
    state: FastRSSState,
    reference_residual_draws: np.ndarray,
    query_rss_residual_draws: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce CP8's stable KNN selection while sorting only the selected k.

    The inherited batch path fully sorts every reference RP. CP11 repeats that
    operation millions of times, while the frozen estimator needs only k=21.
    Partition identifies the exact kth score; explicit cumulative tie handling
    selects the earliest RP keys at the boundary, matching the inherited stable
    sort. The selected k entries are then lexicographically sorted by
    (score, reference index) before averaging, preserving floating-point order.
    """
    reference_draws = np.asarray(reference_residual_draws, dtype=float)
    query_draws = np.asarray(query_rss_residual_draws, dtype=float)
    if reference_draws.ndim != 2 or query_draws.ndim != 2:
        raise ValueError("Residual draws must be two-dimensional")
    if len(reference_draws) != len(query_draws):
        raise ValueError("Reference and query draw batches must have equal length")
    if reference_draws.shape[1] != len(state.reference_base_prediction):
        raise ValueError("Reference draw link count differs from the frozen domain")
    if query_draws.shape[1] != len(state.query_base_prediction):
        raise ValueError("Query draw link count differs from the frozen domain")

    batch = len(reference_draws)
    n_reference = len(state.reference_rp_keys)
    n_query = len(state.query_rp_keys)
    reference_values = np.full((batch, n_reference), np.nan, dtype=float)
    query_values = np.full((batch, n_query), np.nan, dtype=float)
    reference_present = state.reference_link_slot >= 0
    query_present = state.query_link_slot >= 0
    ref_slots = state.reference_link_slot[reference_present]
    query_slots = state.query_link_slot[query_present]
    reference_values[:, reference_present] = (
        state.reference_base_prediction[ref_slots][None, :]
        + reference_draws[:, ref_slots]
    )
    query_values[:, query_present] = (
        state.query_base_prediction[query_slots][None, :]
        + query_draws[:, query_slots]
    )
    reference_valid = np.isfinite(reference_values) & (
        reference_values > RSS_SENTINEL_DBM
    )
    query_valid = np.isfinite(query_values) & (query_values > RSS_SENTINEL_DBM)
    both = query_valid[:, :, None] & reference_valid[:, None, :]
    selected_difference = reference_values[:, None, :] - query_values[:, :, None]
    total_squared = state.fixed_squared_difference[None, :, :] + np.where(
        both, selected_difference**2, 0.0
    )
    total_count = state.fixed_common_count[None, :, :] + both.astype(np.int16)
    score = np.full((batch, n_query, n_reference), np.inf, dtype=float)
    np.divide(total_squared, total_count, out=score, where=total_count > 0)

    k_effective = min(int(state.k), n_reference)
    if k_effective <= 0:
        return (
            np.full((batch, n_query, 2), np.nan, dtype=float),
            np.zeros((batch, n_query), dtype=bool),
        )
    threshold = np.partition(score, kth=k_effective - 1, axis=2)[
        :, :, k_effective - 1
    ]
    lower = score < threshold[:, :, None]
    equal = score == threshold[:, :, None]
    needed = k_effective - lower.sum(axis=2)
    equal_rank = np.cumsum(equal, axis=2)
    selected = lower | (equal & (equal_rank <= needed[:, :, None]))
    if not np.all(selected.sum(axis=2) == k_effective):
        raise RuntimeError("Stable top-k selection did not retain exactly k references")

    # np.nonzero traverses the final reference axis in ascending RP-key order.
    # Sorting the small selected set by score then index reproduces the original
    # stable full argsort, including tie order and summation order.
    selected_indices = np.nonzero(selected)[2].reshape(batch, n_query, k_effective)
    selected_scores = np.take_along_axis(score, selected_indices, axis=2)
    local_order = np.lexsort((selected_indices, selected_scores), axis=2)
    order = np.take_along_axis(selected_indices, local_order, axis=2)
    ordered_scores = np.take_along_axis(score, order, axis=2)
    finite = np.isfinite(ordered_scores)
    positions = state.reference_positions_m[order]
    counts = finite.sum(axis=2)
    estimates = np.full((batch, n_query, 2), np.nan, dtype=float)
    summed = np.where(finite[:, :, :, None], positions, 0.0).sum(axis=2)
    np.divide(summed, counts[:, :, None], out=estimates, where=counts[:, :, None] > 0)
    return estimates, counts > 0


def build_toggle_rtt_state(
    measured_query_rtt: pd.DataFrame,
    frozen_rps: pd.DataFrame,
    predicted_values: pd.DataFrame,
    *,
    ap_id: int,
    loss: str,
) -> ToggleRTTState:
    """Solve the unchanged and selected-AP-present RTT cases once per RP."""
    query_rps = frozen_rps.sort_values("rp_key", kind="stable").reset_index(drop=True)
    query_keys = tuple(query_rps["rp_key"].astype(str))
    predictions = predicted_values.sort_values("rp_key", kind="stable").reset_index(drop=True)
    if tuple(predictions["rp_key"].astype(str)) != query_keys:
        raise RuntimeError("RTT predictions do not cover the frozen validation RP population")
    predicted = predictions["predicted_value"].to_numpy(dtype=float)
    prediction_valid = (
        np.isfinite(predicted)
        & (predicted < RTT_SENTINEL_MM / 1000.0)
        & (predicted > 0.0)
    )
    absent_estimates = np.full((len(query_keys), 2), np.nan, dtype=float)
    present_estimates = np.full((len(query_keys), 2), np.nan, dtype=float)
    absent_success = np.zeros(len(query_keys), dtype=bool)
    present_success = np.zeros(len(query_keys), dtype=bool)
    unchanged = measured_query_rtt.loc[
        measured_query_rtt["AP_id_raw"].astype(int) != int(ap_id)
    ].copy()

    for index, rp_key in enumerate(query_keys):
        fixed = unchanged.loc[unchanged["rp_key"].astype(str).eq(rp_key)].sort_values(
            "AP_id_raw", kind="stable"
        )
        fixed_positions = fixed[["AP_x_m", "AP_y_m"]].to_numpy(dtype=float)
        fixed_ranges = fixed["RTT_m"].to_numpy(dtype=float)
        absent = solve_multilateration(fixed_positions, fixed_ranges, loss=str(loss))
        absent_estimates[index] = absent.estimate_m
        absent_success[index] = absent.success
        if prediction_valid[index]:
            ap_position = predictions.loc[index, ["AP_x_m", "AP_y_m"]].to_numpy(dtype=float)
            all_positions = np.vstack([fixed_positions, ap_position])
            all_ranges = np.concatenate([fixed_ranges, [predicted[index]]])
            ap_ids = np.concatenate([fixed["AP_id_raw"].to_numpy(dtype=int), [int(ap_id)]])
            order = np.argsort(ap_ids, kind="stable")
            present = solve_multilateration(
                all_positions[order], all_ranges[order], loss=str(loss)
            )
            present_estimates[index] = present.estimate_m
            present_success[index] = present.success
        else:
            # A sampled usable state with an invalid predicted magnitude is
            # treated exactly as selected-modality unavailable.
            present_estimates[index] = absent.estimate_m
            present_success[index] = absent.success
    return ToggleRTTState(
        query_rp_keys=query_keys,
        absent_estimates_m=absent_estimates,
        absent_success=absent_success,
        present_estimates_m=present_estimates,
        present_success=present_success,
        prediction_valid=prediction_valid,
    )


def rtt_estimates_from_states(
    state: ToggleRTTState,
    query_states: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    usable = rtt_usable_from_state(query_states)
    valid_present = usable & state.prediction_valid[None, :]
    estimates = np.where(
        valid_present[:, :, None],
        state.present_estimates_m[None, :, :],
        state.absent_estimates_m[None, :, :],
    )
    success = np.where(
        valid_present,
        state.present_success[None, :],
        state.absent_success[None, :],
    )
    invalid_events = usable & ~state.prediction_valid[None, :]
    return estimates, success, invalid_events


def positioning_batch_metrics(
    estimates: np.ndarray,
    success: np.ndarray,
    truth_positions_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return complete-population flag and frozen RMSE/median/P95 metrics."""
    complete = np.asarray(success, dtype=bool).all(axis=1)
    errors = np.linalg.norm(
        np.asarray(estimates, dtype=float) - np.asarray(truth_positions_m)[None, :, :],
        axis=2,
    )
    rmse = np.full(len(estimates), np.nan, dtype=float)
    median = np.full(len(estimates), np.nan, dtype=float)
    p95 = np.full(len(estimates), np.nan, dtype=float)
    if complete.any():
        selected = errors[complete]
        rmse[complete] = np.sqrt(np.mean(selected**2, axis=1))
        median[complete] = np.median(selected, axis=1)
        p95[complete] = np.percentile(selected, 95, axis=1)
    return complete, rmse, median, p95


def hybrid_from_joint_states(
    rss_state: FastRSSState,
    rtt_state: ToggleRTTState,
    reference_states: np.ndarray,
    query_states: np.ndarray,
    *,
    alpha_rss: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    rss_estimates, rss_success, invalid_ref_rss, invalid_query_rss = rss_estimates_from_states(
        rss_state, reference_states, query_states
    )
    rtt_estimates, rtt_success, invalid_query_rtt = rtt_estimates_from_states(
        rtt_state, query_states
    )
    hybrid, success = fuse_hybrid_batch(
        rss_estimates,
        rss_success,
        rtt_estimates,
        rtt_success,
        alpha_rss=float(alpha_rss),
    )
    return hybrid, success, {
        "reference_RSS": invalid_ref_rss,
        "query_RSS": invalid_query_rss,
        "query_RTT": invalid_query_rtt,
    }


def model_seed_inventory() -> list[int]:
    """Expose the immutable training-protocol seed order."""
    return list(SEEDS)
