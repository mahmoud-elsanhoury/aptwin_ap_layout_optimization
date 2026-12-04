# ============================================================
# positioning/unseen_ap_validation.py
# ------------------------------------------------------------
# Purpose:
# - Prepare leakage-safe joint-valid geometry wall-context data for CP6.
# - Fit the frozen XGB specification with one scenario-scoped AP held out.
# - Reuse the frozen CP1 positioning branches for conditions A, B, and C.
#
# Scientific protocol:
# - Read training/validation assets only; reject test and prediction paths.
# - Exclude the held-out AP from fitting and early-stopping validation.
# - Preserve independent RSS/RTT validity and never repair predictions.
# - Compute all three positioning RMSEs on one common successful population.
# ============================================================

"""Scientific helpers for unseen-AP validation."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from xgboost import XGBRegressor

from positioning.data_preparation import (
    RSS_SENTINEL_DBM,
    RTT_SENTINEL_MM,
    PreparedData,
    prepare_measured_geometry,
)
from positioning.hybrid_fusion import align_estimates, fuse_aligned
from positioning.metrics import add_positioning_error
from positioning.rss_knn import build_neighbour_registry, estimate_from_registry
from positioning.rtt_multilateration import estimate_rtt_positions


FEATURES_WALL_CONTEXT = [
    "RX_x",
    "RX_y",
    "AP_x",
    "AP_y",
    "dx",
    "dy",
    "distance",
    "LOS_flag",
    "LOS_known",
    "wall_cross_count_total",
    "wall_cross_count_internal",
    "wall_cross_count_external",
    "obstructed_path",
    "AP_dist_nearest_wall",
    "AP_dist_nearest_external_wall",
    "AP_dist_nearest_internal_wall",
    "RP_dist_nearest_wall",
    "RP_dist_nearest_external_wall",
    "RP_dist_nearest_internal_wall",
    "AP_near_wall_1m",
    "RP_near_wall_1m",
]

FEATURE_MERGE_KEYS = [
    "scenario",
    "rp_key",
    "AP_id_raw",
    "RX_x",
    "RX_y",
    "AP_x",
    "AP_y",
]


@dataclass(frozen=True)
class CP6PreparedData:
    xgb_train_joint_geometry: pd.DataFrame
    xgb_val_joint_geometry: pd.DataFrame
    rss_train: pd.DataFrame
    rss_val: pd.DataFrame
    rtt_train: pd.DataFrame
    rtt_val: pd.DataFrame
    train_rps: pd.DataFrame
    val_rps: pd.DataFrame
    input_paths: tuple[Path, ...]


@dataclass(frozen=True)
class FittedXGB:
    model: XGBRegressor
    predictions: np.ndarray
    validation_rmse_history: list[float]
    best_iteration: int
    stopping_iteration: int
    best_validation_rmse: float


def ensure_training_validation_path(path: Path) -> Path:
    """Reject any official-test or saved-prediction input path."""
    resolved = Path(path).resolve()
    lower_parts = [part.lower() for part in resolved.parts]
    if "predictions" in lower_parts or "test" in resolved.name.lower():
        raise RuntimeError(f"CP6 forbids this input path: {resolved}")
    return resolved


def _attach_wall_context_features(
    frame: pd.DataFrame,
    feature_path: Path,
) -> pd.DataFrame:
    """Attach deterministic label-free features without reading target columns."""
    feature_path = ensure_training_validation_path(feature_path)
    extra_features = [column for column in FEATURES_WALL_CONTEXT if column not in FEATURE_MERGE_KEYS]
    feature_frame = pd.read_csv(
        feature_path,
        usecols=FEATURE_MERGE_KEYS + extra_features,
    )
    if feature_frame.duplicated(FEATURE_MERGE_KEYS).any():
        raise RuntimeError(f"Duplicate geometry feature keys in {feature_path}")

    merged = frame.merge(
        feature_frame,
        on=FEATURE_MERGE_KEYS,
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if len(merged) != len(frame) or not (merged["_merge"] == "both").all():
        counts = merged["_merge"].value_counts().to_dict()
        raise RuntimeError(f"Wall-context feature matching failed for {feature_path}: {counts}")
    merged = merged.drop(columns="_merge")
    values = merged[FEATURES_WALL_CONTEXT].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise RuntimeError(f"Nonfinite wall-context feature in {feature_path}")
    return merged


def aggregate_joint_valid_rows_to_geometry(rows: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the verified AP-RP geometry aggregation before XGB fitting."""
    required = [
        "scenario",
        "rp_key",
        "AP_id_raw",
        *FEATURES_WALL_CONTEXT,
        "RSS_dBm",
        "RTT_m",
    ]
    missing = [column for column in required if column not in rows.columns]
    if missing:
        raise ValueError(f"Joint-valid fitting rows are missing columns: {missing}")
    if rows.empty:
        raise ValueError("Joint-valid fitting rows are empty")

    group_keys = ["scenario", "rp_key", "AP_id_raw"]
    first_features = [column for column in FEATURES_WALL_CONTEXT if column not in group_keys]
    aggregation: dict[str, str] = {column: "first" for column in first_features}
    aggregation.update({"RSS_dBm": "mean", "RTT_m": "mean"})
    geometry = rows.groupby(group_keys, as_index=False, sort=True).agg(aggregation)
    repeat_counts = (
        rows.groupby(group_keys, as_index=False, sort=True)
        .size()
        .rename(columns={"size": "n_repeat_joint_valid"})
    )
    geometry = geometry.merge(
        repeat_counts,
        on=group_keys,
        how="left",
        validate="one_to_one",
    )
    ordered = group_keys + [
        column for column in FEATURES_WALL_CONTEXT if column not in group_keys
    ] + ["RSS_dBm", "RTT_m", "n_repeat_joint_valid"]
    geometry = geometry[ordered].sort_values(group_keys).reset_index(drop=True)
    values = geometry[FEATURES_WALL_CONTEXT + ["RSS_dBm", "RTT_m"]].to_numpy(
        dtype=float
    )
    if not np.isfinite(values).all():
        raise RuntimeError("Geometry aggregation produced nonfinite fitting data")
    return geometry


def verify_geometry_aggregation(
    aggregated: pd.DataFrame,
    verified_geometry_path: Path,
) -> None:
    """Require the runtime aggregation to match the saved verified geometry."""
    verified_geometry_path = ensure_training_validation_path(verified_geometry_path)
    keys_and_values = [
        "scenario",
        "rp_key",
        "AP_id_raw",
        *FEATURES_WALL_CONTEXT,
        "RSS_dBm",
        "RTT_m",
    ]
    keys_and_values = list(dict.fromkeys(keys_and_values))
    verified = pd.read_csv(verified_geometry_path, usecols=keys_and_values)
    verified = verified.sort_values(["scenario", "rp_key", "AP_id_raw"]).reset_index(
        drop=True
    )
    observed = aggregated[keys_and_values].copy().reset_index(drop=True)
    if len(observed) != len(verified):
        raise RuntimeError(
            f"Geometry aggregation row count mismatch for {verified_geometry_path}: "
            f"{len(observed)} != {len(verified)}"
        )
    for column in ["scenario", "rp_key", "AP_id_raw"]:
        if not observed[column].equals(verified[column]):
            raise RuntimeError(
                f"Geometry aggregation identity mismatch in {column} for "
                f"{verified_geometry_path}"
            )
    numeric_columns = [
        column for column in keys_and_values if column not in {"scenario", "rp_key"}
    ]
    if not np.allclose(
        observed[numeric_columns].to_numpy(dtype=float),
        verified[numeric_columns].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-12,
    ):
        raise RuntimeError(
            f"Runtime geometry aggregation differs from {verified_geometry_path}"
        )


def prepare_cp6_data(reference_repo: Path) -> CP6PreparedData:
    """Aggregate original joint-valid fitting rows and prepare CP6 evaluation."""
    reference_repo = Path(reference_repo).resolve()
    measured: PreparedData = prepare_measured_geometry(reference_repo)
    feature_dir = reference_repo / "output_csvs" / "processed_features"
    row_train_path = ensure_training_validation_path(
        feature_dir / "row_train_wall_context.csv"
    )
    row_val_path = ensure_training_validation_path(
        feature_dir / "row_val_wall_context.csv"
    )
    geometry_train_path = ensure_training_validation_path(
        feature_dir / "geometry_train_wall_context.csv"
    )
    val_feature_path = ensure_training_validation_path(
        feature_dir / "geometry_val_wall_context.csv"
    )

    # Preserve the original joint-valid rows, then reproduce their verified
    # AP-RP aggregation before any XGBoost fit or early-stopping operation.
    fitting_columns = [
        "scenario",
        "rp_key",
        "AP_id_raw",
        *FEATURES_WALL_CONTEXT,
        "RSS_dBm",
        "RTT_m",
    ]
    fitting_columns = list(dict.fromkeys(fitting_columns))
    row_train = pd.read_csv(row_train_path, usecols=fitting_columns)
    row_val = pd.read_csv(row_val_path, usecols=fitting_columns)
    xgb_train = aggregate_joint_valid_rows_to_geometry(row_train)
    xgb_val = aggregate_joint_valid_rows_to_geometry(row_val)
    verify_geometry_aggregation(xgb_train, geometry_train_path)
    verify_geometry_aggregation(xgb_val, val_feature_path)

    rss_train = measured.rss_train.copy()
    rss_val = _attach_wall_context_features(measured.rss_val, val_feature_path)
    rtt_train = measured.rtt_train.copy()
    rtt_val = _attach_wall_context_features(measured.rtt_val, val_feature_path)

    train_keys = set(measured.train_rps["rp_key"])
    val_keys = set(measured.val_rps["rp_key"])
    if train_keys.intersection(val_keys):
        raise RuntimeError("CP6 train/validation RP leakage detected")

    return CP6PreparedData(
        xgb_train_joint_geometry=xgb_train,
        xgb_val_joint_geometry=xgb_val,
        rss_train=rss_train,
        rss_val=rss_val,
        rtt_train=rtt_train,
        rtt_val=rtt_val,
        train_rps=measured.train_rps.copy(),
        val_rps=measured.val_rps.copy(),
        input_paths=tuple(measured.input_paths)
        + (row_train_path, row_val_path, geometry_train_path, val_feature_path),
    )


def scenario_ap_inventory(prepared: CP6PreparedData) -> pd.DataFrame:
    """Return the union of evaluable scenario-scoped AP identities."""
    frames = [
        prepared.xgb_train_joint_geometry,
        prepared.xgb_val_joint_geometry,
        prepared.rss_train,
        prepared.rss_val,
        prepared.rtt_train,
        prepared.rtt_val,
    ]
    inventory = (
        pd.concat([frame[["scenario", "AP_id_raw"]] for frame in frames], ignore_index=True)
        .drop_duplicates()
        .sort_values(["scenario", "AP_id_raw"])
        .reset_index(drop=True)
    )
    inventory["AP_id_raw"] = inventory["AP_id_raw"].astype(int)
    return inventory


def split_heldout_ap(
    train_frame: pd.DataFrame,
    early_stopping_frame: pd.DataFrame,
    scenario: str,
    ap_id: int,
    evaluation_frame: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Exclude one AP from original fitting rows and evaluate it separately."""
    scenario = str(scenario)
    ap_id = int(ap_id)
    if evaluation_frame is None:
        evaluation_frame = early_stopping_frame
    train_holdout = (train_frame["scenario"] == scenario) & (
        train_frame["AP_id_raw"].astype(int) == ap_id
    )
    early_holdout = (early_stopping_frame["scenario"] == scenario) & (
        early_stopping_frame["AP_id_raw"].astype(int) == ap_id
    )
    evaluation_holdout = (evaluation_frame["scenario"] == scenario) & (
        evaluation_frame["AP_id_raw"].astype(int) == ap_id
    )
    fitting = train_frame.loc[~train_holdout].copy().reset_index(drop=True)
    early_stopping = early_stopping_frame.loc[~early_holdout].copy().reset_index(drop=True)
    evaluation = evaluation_frame.loc[evaluation_holdout].copy().reset_index(drop=True)

    for label, frame in [("fitting", fitting), ("early_stopping", early_stopping)]:
        leaked = (frame["scenario"] == scenario) & (frame["AP_id_raw"].astype(int) == ap_id)
        if leaked.any():
            raise RuntimeError(f"Held-out AP leaked into {label}: {scenario}/AP{ap_id}")
    return fitting, early_stopping, evaluation


def _set_xgb_seed(seed: int) -> None:
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def fit_frozen_xgb(
    fitting: pd.DataFrame,
    early_stopping: pd.DataFrame,
    evaluation: pd.DataFrame,
    *,
    target: str,
    features: list[str],
    base_parameters: dict[str, Any],
    seed: int,
) -> FittedXGB:
    """Fit one frozen XGB run and predict only the held-out validation links."""
    if fitting.empty or early_stopping.empty or evaluation.empty:
        raise ValueError("Fitting, early-stopping, and evaluation data must be nonempty")
    required = features + [target]
    for label, frame in [
        ("fitting", fitting),
        ("early_stopping", early_stopping),
        ("evaluation", evaluation),
    ]:
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(f"{label} data missing columns: {missing}")

    x_fit = fitting[features].to_numpy(dtype=np.float32)
    y_fit = fitting[target].to_numpy(dtype=np.float32)
    x_early = early_stopping[features].to_numpy(dtype=np.float32)
    y_early = early_stopping[target].to_numpy(dtype=np.float32)
    x_eval = evaluation[features].to_numpy(dtype=np.float32)
    for label, values in [
        ("x_fit", x_fit),
        ("y_fit", y_fit),
        ("x_early", x_early),
        ("y_early", y_early),
        ("x_eval", x_eval),
    ]:
        if not np.isfinite(values).all():
            raise RuntimeError(f"Nonfinite values in {label}")

    _set_xgb_seed(seed)
    parameters = dict(base_parameters)
    parameters["random_state"] = int(seed)
    model = XGBRegressor(**parameters)
    model.fit(
        x_fit,
        y_fit,
        eval_set=[(x_early, y_early)],
        verbose=False,
    )

    history = [float(value) for value in model.evals_result()["validation_0"]["rmse"]]
    if not history:
        raise RuntimeError("XGBoost returned no validation history")
    best_iteration = int(model.best_iteration)
    if not 0 <= best_iteration < len(history):
        raise RuntimeError("XGBoost best iteration is outside the validation history")
    predictions = model.predict(
        x_eval,
        iteration_range=(0, best_iteration + 1),
    ).astype(float)
    return FittedXGB(
        model=model,
        predictions=predictions,
        validation_rmse_history=history,
        best_iteration=best_iteration,
        stopping_iteration=len(history) - 1,
        best_validation_rmse=float(history[best_iteration]),
    )


def measurement_prediction_finite_mask(predictions) -> np.ndarray:
    """Evaluate every finite prediction for held-out-link measurement RMSE."""
    return np.isfinite(np.asarray(predictions, dtype=float))


def positioning_prediction_validity_mask(
    modality: str,
    predictions,
) -> np.ndarray:
    """Apply frozen twin-side physical validity only before positioning."""
    values = np.asarray(predictions, dtype=float)
    modality = modality.upper()
    if modality == "RSS":
        return np.isfinite(values) & (values > RSS_SENTINEL_DBM)
    if modality == "RTT":
        return np.isfinite(values) & (values < RTT_SENTINEL_MM / 1000.0)
    raise ValueError(f"Unsupported modality: {modality}")


def build_residual_rows(
    evaluation: pd.DataFrame,
    predictions,
    *,
    scenario: str,
    ap_id: int,
    seed: int,
    modality: str,
) -> pd.DataFrame:
    """Preserve one row per held-out validation link, including invalid predictions."""
    modality = modality.upper()
    target = "RSS_dBm" if modality == "RSS" else "RTT_m"
    values = np.asarray(predictions, dtype=float)
    if len(values) != len(evaluation):
        raise ValueError("Prediction count does not match held-out evaluation links")
    finite = measurement_prediction_finite_mask(values)
    out = evaluation[
        [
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
            target,
        ]
    ].copy()
    out = out.rename(columns={target: "measured_value"})
    out.insert(1, "heldout_scenario", str(scenario))
    out.insert(2, "heldout_AP_id", int(ap_id))
    out.insert(3, "seed", int(seed))
    out.insert(4, "modality", modality)
    out["predicted_value"] = values
    out["prediction_finite"] = finite
    out["residual_pred_minus_measured"] = np.nan
    out.loc[finite, "residual_pred_minus_measured"] = (
        out.loc[finite, "predicted_value"] - out.loc[finite, "measured_value"]
    )
    return out


def residual_rmse(residuals: pd.DataFrame) -> tuple[float, int]:
    finite = residuals.loc[residuals["prediction_finite"].astype(bool)]
    if finite.empty:
        return np.nan, 0
    errors = finite["residual_pred_minus_measured"].to_numpy(dtype=float)
    return float(np.sqrt(np.mean(errors**2))), int(len(errors))


def predicted_measurement_frame(
    measured_heldout: pd.DataFrame,
    residuals: pd.DataFrame,
    *,
    modality: str,
) -> pd.DataFrame:
    """Replace only the held-out AP target with independently valid predictions."""
    modality = modality.upper()
    target = "RSS_dBm" if modality == "RSS" else "RTT_m"
    prediction = residuals[
        ["scenario", "rp_key", "AP_id_raw", "predicted_value"]
    ].copy()
    merged = measured_heldout.merge(
        prediction,
        on=["scenario", "rp_key", "AP_id_raw"],
        how="left",
        validate="one_to_one",
    )
    valid = positioning_prediction_validity_mask(
        modality,
        merged["predicted_value"].to_numpy(dtype=float),
    )
    out = merged.loc[valid, measured_heldout.columns].copy()
    out[target] = merged.loc[valid, "predicted_value"].to_numpy(dtype=float)
    if modality == "RTT":
        # Sentinel-valid negative predictions remain visible as measurements,
        # but the unchanged range solver will reject them as physically unusable.
        out["RTT_solver_valid"] = np.isfinite(out["RTT_m"]) & (out["RTT_m"] > 0.0)
    return out.reset_index(drop=True)


def estimate_rss_positions_for_population(
    reference_rss: pd.DataFrame,
    query_rss: pd.DataFrame,
    validation_rps: pd.DataFrame,
    *,
    k: int,
) -> pd.DataFrame:
    """Run frozen KNN and explicitly retain RPs with no query fingerprint."""
    registry = build_neighbour_registry(reference_rss, query_rss)
    estimated = estimate_from_registry(registry, k=int(k), weighted=False)
    estimate_lookup = {
        (str(row.scenario), str(row.rp_key)): row._asdict()
        for row in estimated.itertuples(index=False)
    }
    rows: list[dict] = []
    for rp in validation_rps.itertuples(index=False):
        key = (str(rp.scenario), str(rp.rp_key))
        if key in estimate_lookup:
            row = estimate_lookup[key]
            if not np.allclose(
                [row["true_x_m"], row["true_y_m"]],
                [float(rp.RP_x_m), float(rp.RP_y_m)],
                rtol=0.0,
                atol=1e-12,
            ):
                raise RuntimeError(f"RSS truth-coordinate mismatch for {key}")
            rows.append(row)
        else:
            rows.append(
                {
                    "scenario": key[0],
                    "rp_key": key[1],
                    "true_x_m": float(rp.RP_x_m),
                    "true_y_m": float(rp.RP_y_m),
                    "estimate_x_m": np.nan,
                    "estimate_y_m": np.nan,
                    "success": False,
                    "failure_reason": "no_query_rss_links",
                    "method": "knn",
                    "k": int(k),
                    "n_query_aps": 0,
                    "n_comparable_references": 0,
                    "effective_k": 0,
                    "nearest_rss_rmse_db": np.nan,
                    "nearest_common_ap_count": 0,
                }
            )
    return pd.DataFrame(rows)


def run_frozen_positioning_branches(
    reference_rss: pd.DataFrame,
    query_rss: pd.DataFrame,
    query_rtt: pd.DataFrame,
    validation_rps: pd.DataFrame,
    frozen_config: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    """Run the exact frozen CP1 RSS, RTT, and hybrid estimators."""
    rss = estimate_rss_positions_for_population(
        reference_rss,
        query_rss,
        validation_rps,
        k=int(frozen_config["rss"]["k"]),
    )
    rtt = estimate_rtt_positions(
        query_rtt,
        validation_rps,
        loss=str(frozen_config["rtt"]["loss"]),
    )
    hybrid = fuse_aligned(
        align_estimates(rss, rtt),
        float(frozen_config["hybrid"]["alpha_RSS"]),
    )
    return {"RSS": rss, "RTT": rtt, "HYBRID": hybrid}


def compare_positioning_conditions(
    condition_estimates: dict[str, dict[str, pd.DataFrame]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare A/B/C on their triple-intersection successful RP population."""
    required_conditions = {"A_removed", "B_measured", "C_twin"}
    if set(condition_estimates) != required_conditions:
        raise ValueError(f"Expected positioning conditions {sorted(required_conditions)}")

    metric_rows: list[dict] = []
    estimate_rows: list[pd.DataFrame] = []
    for branch in ["RSS", "RTT", "HYBRID"]:
        wide: pd.DataFrame | None = None
        for condition in ["A_removed", "B_measured", "C_twin"]:
            enriched = add_positioning_error(condition_estimates[condition][branch])
            if enriched.duplicated(["scenario", "rp_key"]).any():
                raise RuntimeError(f"Duplicate positioning RP for {branch}/{condition}")
            saved = enriched.copy()
            saved.insert(0, "condition", condition)
            saved.insert(0, "branch", branch)
            estimate_rows.append(saved)

            columns = ["scenario", "rp_key", "success", "positioning_error_m"]
            part = enriched[columns].rename(
                columns={
                    "success": f"success_{condition}",
                    "positioning_error_m": f"error_{condition}",
                }
            )
            wide = part if wide is None else wide.merge(
                part,
                on=["scenario", "rp_key"],
                how="outer",
                validate="one_to_one",
            )
        assert wide is not None
        for condition in ["A_removed", "B_measured", "C_twin"]:
            wide[f"success_{condition}"] = (
                wide[f"success_{condition}"].fillna(False).astype(bool)
            )
        common = (
            wide["success_A_removed"]
            & wide["success_B_measured"]
            & wide["success_C_twin"]
        )
        n_total = int(len(wide))
        n_common = int(common.sum())

        rmse: dict[str, float] = {}
        for condition in ["A_removed", "B_measured", "C_twin"]:
            errors = wide.loc[common, f"error_{condition}"].to_numpy(dtype=float)
            rmse[condition] = (
                float(np.sqrt(np.mean(errors**2))) if n_common else np.nan
            )
        status = "defined" if n_common else "unavailable_no_common_successful_rps"
        metric_rows.append(
            {
                "branch": branch,
                "n_total_rps": n_total,
                "n_success_A_removed": int(wide["success_A_removed"].sum()),
                "n_success_B_measured": int(wide["success_B_measured"].sum()),
                "n_success_C_twin": int(wide["success_C_twin"].sum()),
                "n_failed_A_removed": n_total - int(wide["success_A_removed"].sum()),
                "n_failed_B_measured": n_total - int(wide["success_B_measured"].sum()),
                "n_failed_C_twin": n_total - int(wide["success_C_twin"].sum()),
                "n_common_successful_rps": n_common,
                "RMSE_A_removed_m": rmse["A_removed"],
                "RMSE_B_measured_m": rmse["B_measured"],
                "RMSE_C_twin_m": rmse["C_twin"],
                "S_measured_m": rmse["A_removed"] - rmse["B_measured"],
                "S_twin_m": rmse["A_removed"] - rmse["C_twin"],
                "contribution_error_m": (
                    rmse["B_measured"] - rmse["C_twin"]
                ),
                "status": status,
            }
        )
    estimates = pd.concat(estimate_rows, ignore_index=True)
    return pd.DataFrame(metric_rows), estimates


def aggregate_measurement_fidelity(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Report mean and sample standard deviation over all specified seeds."""
    rows: list[dict] = []
    group_columns = ["scenario", "heldout_AP_id", "modality"]
    for keys, group in per_seed.groupby(group_columns, sort=True):
        scenario, ap_id, modality = keys
        defined = group.loc[
            (group["status"] == "complete") & np.isfinite(group["RMSE"])
        ]
        values = defined["RMSE"].to_numpy(dtype=float)
        rows.append(
            {
                "scenario": scenario,
                "heldout_AP_id": int(ap_id),
                "modality": modality,
                "unit": str(group["unit"].iloc[0]),
                "n_seeds_total": int(group["seed"].nunique()),
                "n_seeds_defined": int(defined["seed"].nunique()),
                "RMSE_mean": float(values.mean()) if len(values) else np.nan,
                "RMSE_std": (
                    float(values.std(ddof=1))
                    if len(values) > 1
                    else (0.0 if len(values) else np.nan)
                ),
                "n_links_total_per_seed": (
                    int(group["n_holdout_links"].iloc[0])
                    if group["n_holdout_links"].nunique() == 1
                    else np.nan
                ),
                "n_finite_evaluated_links_min": int(
                    group["n_finite_evaluated_links"].min()
                ),
                "n_finite_evaluated_links_max": int(
                    group["n_finite_evaluated_links"].max()
                ),
                "n_nonfinite_predictions_across_seeds": int(
                    group["n_nonfinite_predictions"].sum()
                ),
                "status": "defined" if len(values) else "unavailable",
            }
        )
    return pd.DataFrame(rows)


def aggregate_positioning_contribution(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Aggregate specified positioning quantities across seeds without selection."""
    metric_columns = [
        "RMSE_A_removed_m",
        "RMSE_B_measured_m",
        "RMSE_C_twin_m",
        "S_measured_m",
        "S_twin_m",
        "contribution_error_m",
    ]
    rows: list[dict] = []
    for keys, group in per_seed.groupby(
        ["scenario", "heldout_AP_id", "branch"], sort=True
    ):
        scenario, ap_id, branch = keys
        defined = group.loc[group["status"] == "defined"].copy()
        row: dict[str, Any] = {
            "scenario": scenario,
            "heldout_AP_id": int(ap_id),
            "branch": branch,
            "n_seeds_total": int(group["seed"].nunique()),
            "n_seeds_defined": int(defined["seed"].nunique()),
            "n_common_successful_rps_min": int(group["n_common_successful_rps"].min()),
            "n_common_successful_rps_max": int(group["n_common_successful_rps"].max()),
            "n_failed_A_removed_across_seeds": int(group["n_failed_A_removed"].sum()),
            "n_failed_B_measured_across_seeds": int(group["n_failed_B_measured"].sum()),
            "n_failed_C_twin_across_seeds": int(group["n_failed_C_twin"].sum()),
            "status": "defined" if not defined.empty else "unavailable",
        }
        for column in metric_columns:
            values = defined[column].dropna().to_numpy(dtype=float)
            row[f"{column}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{column}_std"] = (
                float(values.std(ddof=1))
                if len(values) > 1
                else (0.0 if len(values) else np.nan)
            )
        rows.append(row)
    return pd.DataFrame(rows)


def compute_contribution_rankings(
    per_seed: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank measured and twin contributions within scenario, branch, and seed."""
    ranked_parts: list[pd.DataFrame] = []
    summary_rows: list[dict] = []
    group_columns = ["scenario", "branch", "seed"]
    for keys, group in per_seed.groupby(group_columns, sort=True):
        scenario, branch, seed = keys
        ranked = group.copy()
        eligible = (
            (ranked["status"] == "defined")
            & np.isfinite(ranked["S_measured_m"])
            & np.isfinite(ranked["S_twin_m"])
        )
        ranked["ranking_eligible"] = eligible
        ranked["measured_contribution_rank"] = np.nan
        ranked["twin_contribution_rank"] = np.nan
        ranked.loc[eligible, "measured_contribution_rank"] = ranked.loc[
            eligible, "S_measured_m"
        ].rank(method="average", ascending=False)
        ranked.loc[eligible, "twin_contribution_rank"] = ranked.loc[
            eligible, "S_twin_m"
        ].rank(method="average", ascending=False)
        ranked_parts.append(ranked)

        measured = ranked.loc[eligible, "S_measured_m"].to_numpy(dtype=float)
        twin = ranked.loc[eligible, "S_twin_m"].to_numpy(dtype=float)
        if len(measured) < 2:
            rho = np.nan
            status = "undefined_insufficient_aps"
        elif np.all(measured == measured[0]) or np.all(twin == twin[0]):
            rho = np.nan
            status = "undefined_constant_contribution"
        else:
            rho = float(spearmanr(measured, twin).statistic)
            status = "defined" if np.isfinite(rho) else "undefined_nonfinite"
        summary_rows.append(
            {
                "scenario": str(scenario),
                "branch": str(branch),
                "seed": int(seed),
                "n_APs_total": int(len(group)),
                "n_APs_used": int(eligible.sum()),
                "spearman_rho": rho,
                "status": status,
            }
        )
    ranked_frame = (
        pd.concat(ranked_parts, ignore_index=True)
        if ranked_parts
        else pd.DataFrame()
    )
    return ranked_frame, pd.DataFrame(summary_rows)


def aggregate_ranking_fidelity(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Summarize defined scenario-level Spearman results across repetitions."""
    rows: list[dict] = []
    for keys, group in per_seed.groupby(["scenario", "branch"], sort=True):
        scenario, branch = keys
        defined = group.loc[
            (group["status"] == "defined") & np.isfinite(group["spearman_rho"])
        ]
        values = defined["spearman_rho"].to_numpy(dtype=float)
        rows.append(
            {
                "scenario": str(scenario),
                "branch": str(branch),
                "n_seeds_total": int(group["seed"].nunique()),
                "n_seeds_defined": int(defined["seed"].nunique()),
                "spearman_rho_mean": (
                    float(values.mean()) if len(values) else np.nan
                ),
                "spearman_rho_std": (
                    float(values.std(ddof=1))
                    if len(values) > 1
                    else (0.0 if len(values) else np.nan)
                ),
                "n_APs_used_min": int(group["n_APs_used"].min()),
                "n_APs_used_max": int(group["n_APs_used"].max()),
                "status": "defined" if len(values) else "undefined",
            }
        )
    return pd.DataFrame(rows)
