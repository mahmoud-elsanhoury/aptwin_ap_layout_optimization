# ============================================================
# availability/link_availability.py
# ------------------------------------------------------------
# Purpose:
# - Reconstruct repeated RSS/RTT availability from raw training scans.
# - Build relocation-generatable structured and LAMS representations.
# - Fit held-out-AP probability models with grouped-binomial likelihoods.
# - Score probabilities with AP-RP identities as the scientific unit.
#
# Scientific protocol:
# - Official-test files and saved AP-Twin predictions are forbidden.
# - Repetitions remain together in the frozen RP partition.
# - The held-out AP is absent from fitting, preprocessing, and early stopping.
# - No probability threshold, clipping, imputation, or link sampling is used.
# ============================================================

"""Scientific helpers for floorplan-aware availability modelling."""

from __future__ import annotations

import json
import random
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates
from scipy.special import xlogy
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from positioning.relocation_compatible_validation import (
    FEATURES_RELOCATION_COMPATIBLE,
    compute_relocation_compatible_features,
    load_wall_geometries,
)


# ============================================================
# Section 1 — Frozen representation and target definitions
# ============================================================

FEATURES_GEOMETRY = FEATURES_RELOCATION_COMPATIBLE[:7]
FEATURES_PATH_OBSTRUCTION = FEATURES_RELOCATION_COMPATIBLE[:11]
FEATURES_FULL_WALL_CONTEXT = list(FEATURES_RELOCATION_COMPATIBLE)

STRUCTURED_REPRESENTATIONS = {
    "geometry": FEATURES_GEOMETRY,
    "geometry_path_obstruction": FEATURES_PATH_OBSTRUCTION,
    "full_wall_context": FEATURES_FULL_WALL_CONTEXT,
}

RSS_SENTINEL_DBM = -200.0
RTT_SENTINEL_MM = 100000.0
SEEDS = [11, 22, 33, 44, 55]

IDENTITY_COLUMNS = [
    "scenario",
    "AP_id_raw",
    "rp_key",
    "RX_x",
    "RX_y",
]

LAMS_SIZE = 40
LAMS_RASTER_RES_GRID_UNITS = 0.25
LAMS_WALL_LINE_WIDTH_PX = 2
LAMS_SPAN_SCALE = 1.0
LAMS_MIN_DISTANCE_GRID_UNITS = 1e-6


@dataclass(frozen=True)
class AvailabilityData:
    """Complete training-side AP-RP availability identities and provenance."""

    identities: pd.DataFrame
    target_audit: pd.DataFrame
    unavailable_aps: pd.DataFrame
    input_paths: tuple[Path, ...]


@dataclass(frozen=True)
class FittedAvailabilityXGB:
    model: XGBRegressor
    probabilities: np.ndarray
    validation_log_loss_history: list[float]
    best_iteration: int
    stopping_iteration: int
    best_validation_log_loss: float


@dataclass(frozen=True)
class FittedAvailabilityCNN:
    model: nn.Module
    probabilities: np.ndarray
    history: pd.DataFrame
    best_epoch: int
    stopping_epoch: int
    best_validation_log_loss: float
    distance_mean: float
    distance_scale: float


# ============================================================
# Section 2 — Input guards and raw-schema parsing
# ============================================================

def ensure_cp10_input_path(path: Path) -> Path:
    """Reject official-test and saved-prediction inputs before any read."""
    resolved = Path(path).resolve()
    parts = [part.lower() for part in resolved.parts]
    if "predictions" in parts or "test" in resolved.name.lower():
        raise RuntimeError(f"CP10 forbids this input path: {resolved}")
    return resolved


def normalize_block_name(name: str) -> str:
    text = str(name).strip().lower().rstrip(":")
    return re.sub(r"\s+", " ", text)


def _parse_float_list(line: str) -> list[float]:
    if ":" not in line:
        return []
    return [
        float(item.strip())
        for item in line.split(":", 1)[1].split(",")
        if item.strip()
    ]


def parse_ap_coordinate_blocks(path: Path) -> dict[str, list[tuple[float, float]]]:
    """Parse the verified coordinate text format without reading radio data."""
    path = ensure_cp10_input_path(path)
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    blocks: dict[str, list[tuple[float, float]]] = {}
    current_name: str | None = None
    current_x: list[float] | None = None
    for line in lines:
        lower = line.lower()
        if lower.startswith("ap x"):
            current_x = _parse_float_list(line)
        elif lower.startswith("ap y"):
            if current_name is None or current_x is None:
                raise ValueError(f"Malformed coordinate block near: {line}")
            y_values = _parse_float_list(line)
            if len(current_x) != len(y_values):
                raise ValueError(f"Coordinate X/Y mismatch in {current_name}")
            blocks[normalize_block_name(current_name)] = list(zip(current_x, y_values))
            current_x = None
        else:
            current_name = line
    return blocks


def find_measurement_columns(frame: pd.DataFrame) -> tuple[dict[int, str], dict[int, str]]:
    """Return raw AP-indexed RTT and RSS columns."""
    rtt_columns: dict[int, str] = {}
    rss_columns: dict[int, str] = {}
    rtt_pattern = re.compile(r"AP\s*(\d+)\s*RTT", re.IGNORECASE)
    rss_pattern = re.compile(r"AP\s*(\d+)\s*RSS", re.IGNORECASE)
    for column in frame.columns:
        text = str(column).strip()
        rtt_match = rtt_pattern.search(text)
        rss_match = rss_pattern.search(text)
        if rtt_match:
            rtt_columns[int(rtt_match.group(1))] = str(column)
        if rss_match:
            rss_columns[int(rss_match.group(1))] = str(column)
    return rtt_columns, rss_columns


def find_xy_columns(frame: pd.DataFrame) -> tuple[str, str]:
    columns = {str(column).strip().lower(): str(column) for column in frame.columns}
    x_column = next((columns[name] for name in ["x", "rx_x", "rp_x"] if name in columns), None)
    y_column = next((columns[name] for name in ["y", "rx_y", "rp_y"] if name in columns), None)
    if x_column is None or y_column is None:
        raise ValueError(f"Raw coordinate columns are unavailable: {list(frame.columns)}")
    return x_column, y_column


def make_rp_keys(scenario: str, x_values: pd.Series, y_values: pd.Series) -> pd.Series:
    """Reproduce the verified AP-Twin RP key construction exactly."""
    return (
        str(scenario)
        + "_"
        + pd.to_numeric(x_values, errors="raise").round(4).astype(str)
        + "_"
        + pd.to_numeric(y_values, errors="raise").round(4).astype(str)
    )


def classify_measurements(values: pd.Series, modality: str) -> pd.DataFrame:
    """Classify every raw repetition without merging distinct RTT failure modes."""
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(numeric)
    modality = str(modality).upper()
    if modality == "RSS":
        usable = finite & (numeric > RSS_SENTINEL_DBM)
        raw_sentinel = finite & (numeric <= RSS_SENTINEL_DBM)
        finite_nonpositive = np.zeros(len(numeric), dtype=bool)
    elif modality == "RTT":
        raw_sentinel = finite & (numeric >= RTT_SENTINEL_MM)
        finite_nonpositive = finite & (numeric < RTT_SENTINEL_MM) & (numeric <= 0.0)
        usable = finite & (numeric < RTT_SENTINEL_MM) & (numeric > 0.0)
    else:
        raise ValueError(f"Unsupported modality: {modality}")
    nonfinite = ~finite
    classified = pd.DataFrame(
        {
            "usable": usable,
            "raw_no_measurement_sentinel": raw_sentinel,
            "finite_nonpositive": finite_nonpositive,
            "nonfinite": nonfinite,
        }
    )
    category_sum = classified.astype(int).sum(axis=1)
    if not (category_sum == 1).all():
        raise RuntimeError(f"{modality} validity categories are not exhaustive and exclusive")
    return classified


# ============================================================
# Section 3 — Availability reconstruction and feature generation
# ============================================================

def _load_partition_map(reference_repo: Path, config: dict[str, Any]) -> tuple[dict[str, str], list[Path]]:
    mapping: dict[str, str] = {}
    paths: list[Path] = []
    for partition in ["train", "validation"]:
        path = ensure_cp10_input_path(reference_repo / config["partition_sources"][partition])
        frame = pd.read_csv(path, usecols=["scenario", "rp_key"])
        keys = frame[["scenario", "rp_key"]].drop_duplicates()
        for row in keys.itertuples(index=False):
            key = str(row.rp_key)
            if key in mapping and mapping[key] != partition:
                raise RuntimeError(f"RP crosses CP10 partitions: {key}")
            mapping[key] = partition
        paths.append(path)
    return mapping, paths


def _load_dead_ap_map(reference_repo: Path, config: dict[str, Any]) -> tuple[dict[str, set[int]], Path]:
    path = ensure_cp10_input_path(reference_repo / config["partition_sources"]["dead_ap_audit"])
    frame = pd.read_csv(path)
    required = ["scenario", "AP_id_raw", "is_removed_from_regression"]
    missing = [column for column in required if column not in frame]
    if missing:
        raise ValueError(f"Dead-AP audit is missing columns: {missing}")
    dead: dict[str, set[int]] = {}
    for scenario, group in frame.groupby("scenario", sort=True):
        removed = group.loc[group["is_removed_from_regression"].astype(bool), "AP_id_raw"]
        dead[str(scenario)] = set(removed.astype(int))
    return dead, path


def _aggregate_one_ap_modality(
    base: pd.DataFrame,
    values: pd.Series,
    *,
    scenario: str,
    ap_id: int,
    modality: str,
    ap_coordinate: tuple[float, float] | None,
) -> pd.DataFrame:
    classified = classify_measurements(values, modality)
    work = base.reset_index(drop=True).copy()
    for column in classified:
        work[column] = classified[column].to_numpy(dtype=bool)
    grouped = (
        work.groupby(["rp_key", "partition", "RX_x", "RX_y"], as_index=False, sort=True)
        .agg(
            n_total=("usable", "size"),
            n_success=("usable", "sum"),
            n_raw_no_measurement_sentinel=("raw_no_measurement_sentinel", "sum"),
            n_finite_nonpositive=("finite_nonpositive", "sum"),
            n_nonfinite=("nonfinite", "sum"),
        )
    )
    grouped.insert(0, "modality", str(modality).upper())
    grouped.insert(0, "AP_id_raw", int(ap_id))
    grouped.insert(0, "scenario", str(scenario))
    grouped["n_unusable"] = grouped["n_total"] - grouped["n_success"]
    grouped["empirical_availability"] = grouped["n_success"] / grouped["n_total"]
    grouped["AP_x"] = np.nan if ap_coordinate is None else float(ap_coordinate[0])
    grouped["AP_y"] = np.nan if ap_coordinate is None else float(ap_coordinate[1])
    grouped["coordinate_available"] = ap_coordinate is not None
    component_sum = (
        grouped["n_success"]
        + grouped["n_raw_no_measurement_sentinel"]
        + grouped["n_finite_nonpositive"]
        + grouped["n_nonfinite"]
    )
    if not component_sum.equals(grouped["n_total"]):
        raise RuntimeError(f"Availability denominator audit failed for {scenario}/AP{ap_id}/{modality}")
    return grouped


def reconstruct_availability(reference_repo: Path, config: dict[str, Any]) -> AvailabilityData:
    """Reconstruct every training-side repetition denominator from raw wide CSVs."""
    reference_repo = Path(reference_repo).resolve()
    partition_map, partition_paths = _load_partition_map(reference_repo, config)
    dead_by_scenario, dead_path = _load_dead_ap_map(reference_repo, config)

    coordinate_blocks: dict[str, dict[str, list[tuple[float, float]]]] = {}
    coordinate_paths: list[Path] = []
    for batch, relative in config["coordinate_sources"].items():
        path = ensure_cp10_input_path(reference_repo / relative)
        coordinate_blocks[str(batch)] = parse_ap_coordinate_blocks(path)
        coordinate_paths.append(path)

    identity_frames: list[pd.DataFrame] = []
    audit_rows: list[dict[str, Any]] = []
    unavailable_rows: list[dict[str, Any]] = []
    raw_paths: list[Path] = []

    for scenario, relative in config["raw_sources"].items():
        path = ensure_cp10_input_path(reference_repo / relative)
        raw = pd.read_csv(path, low_memory=False)
        raw_paths.append(path)
        x_column, y_column = find_xy_columns(raw)
        rtt_columns, rss_columns = find_measurement_columns(raw)
        ap_ids = sorted(set(rtt_columns).intersection(rss_columns))
        if not ap_ids:
            raise RuntimeError(f"No paired raw AP columns found for {scenario}")

        base = pd.DataFrame(
            {
                "RX_x": pd.to_numeric(raw[x_column], errors="raise").astype(float),
                "RX_y": pd.to_numeric(raw[y_column], errors="raise").astype(float),
            }
        )
        base["rp_key"] = make_rp_keys(scenario, base["RX_x"], base["RX_y"])
        unknown = sorted(set(base["rp_key"]) - set(partition_map))
        if unknown:
            raise RuntimeError(f"Raw RPs lack a frozen partition in {scenario}: {unknown[:3]}")
        base["partition"] = base["rp_key"].map(partition_map)
        if base["partition"].isna().any():
            raise RuntimeError(f"Incomplete partition assignment in {scenario}")

        repeated_counts = base.groupby("rp_key", sort=True).size()
        if repeated_counts.empty or (repeated_counts <= 0).any():
            raise RuntimeError(f"Ambiguous repeated-observation denominator in {scenario}")

        batch, block_name = config["scenario_coordinate_blocks"][scenario]
        coordinates = coordinate_blocks[str(batch)][normalize_block_name(block_name)]
        dead_ids = dead_by_scenario.get(str(scenario), set())
        active_ids = [ap_id for ap_id in ap_ids if ap_id not in dead_ids]
        if len(active_ids) != len(coordinates):
            raise RuntimeError(
                f"AP coordinate mismatch in {scenario}: {len(active_ids)} active APs, "
                f"{len(coordinates)} coordinates"
            )
        coordinate_map = dict(zip(active_ids, coordinates))

        for ap_id in ap_ids:
            coordinate = coordinate_map.get(ap_id)
            if coordinate is None:
                unavailable_rows.append(
                    {
                        "scenario": scenario,
                        "AP_id_raw": int(ap_id),
                        "reason": "no_AP_coordinate_after_verified_dead_AP_exclusion",
                    }
                )
            for modality, columns in [("RSS", rss_columns), ("RTT", rtt_columns)]:
                identity_frame = _aggregate_one_ap_modality(
                    base,
                    raw[columns[ap_id]],
                    scenario=scenario,
                    ap_id=ap_id,
                    modality=modality,
                    ap_coordinate=coordinate,
                )
                identity_frames.append(identity_frame)
                audit_rows.append(
                    {
                        "scenario": scenario,
                        "AP_id_raw": int(ap_id),
                        "modality": modality,
                        "coordinate_available": coordinate is not None,
                        "n_AP_RP_identities": int(len(identity_frame)),
                        "n_total": int(identity_frame["n_total"].sum()),
                        "n_success": int(identity_frame["n_success"].sum()),
                        "n_unusable": int(identity_frame["n_unusable"].sum()),
                        "n_raw_no_measurement_sentinel": int(
                            identity_frame["n_raw_no_measurement_sentinel"].sum()
                        ),
                        "n_finite_nonpositive": int(identity_frame["n_finite_nonpositive"].sum()),
                        "n_nonfinite": int(identity_frame["n_nonfinite"].sum()),
                        "empirical_availability": float(
                            identity_frame["n_success"].sum() / identity_frame["n_total"].sum()
                        ),
                        "repetitions_per_RP": ",".join(
                            str(int(value)) for value in sorted(identity_frame["n_total"].unique())
                        ),
                    }
                )

    identities = pd.concat(identity_frames, ignore_index=True)
    active = identities["coordinate_available"].astype(bool)
    unique_geometry = (
        identities.loc[active, ["scenario", "AP_id_raw", "rp_key", "RX_x", "RX_y", "AP_x", "AP_y"]]
        .drop_duplicates()
        .sort_values(["scenario", "AP_id_raw", "rp_key"])
        .reset_index(drop=True)
    )
    walls_path = ensure_cp10_input_path(reference_repo / config["floorplan_source"])
    walls = load_wall_geometries(walls_path)
    features = compute_relocation_compatible_features(unique_geometry, walls)
    # Coordinate inputs are already present in the identity frame. Append only
    # derived columns so merge keys remain unique and auditable.
    derived_features = features.drop(columns=["RX_x", "RX_y", "AP_x", "AP_y"])
    feature_frame = pd.concat([unique_geometry, derived_features], axis=1)
    merge_keys = ["scenario", "AP_id_raw", "rp_key", "RX_x", "RX_y", "AP_x", "AP_y"]
    identities = identities.merge(feature_frame, on=merge_keys, how="left", validate="many_to_one")
    active_after_merge = identities["coordinate_available"].astype(bool)
    if identities.loc[active_after_merge, FEATURES_FULL_WALL_CONTEXT].isna().any().any():
        raise RuntimeError("Active availability identities are missing floorplan features")
    identities = identities.sort_values(
        ["scenario", "modality", "AP_id_raw", "rp_key"]
    ).reset_index(drop=True)
    if identities.duplicated(["scenario", "modality", "AP_id_raw", "rp_key"]).any():
        raise RuntimeError("Duplicate AP-RP availability identity after reconstruction")

    return AvailabilityData(
        identities=identities,
        target_audit=pd.DataFrame(audit_rows).sort_values(
            ["scenario", "AP_id_raw", "modality"]
        ).reset_index(drop=True),
        unavailable_aps=pd.DataFrame(unavailable_rows).drop_duplicates().reset_index(drop=True),
        input_paths=tuple(raw_paths + coordinate_paths + partition_paths + [dead_path, walls_path]),
    )


def verify_feature_reproduction(
    identities: pd.DataFrame,
    reference_repo: Path,
    *,
    tolerance: float = 1e-12,
) -> dict[str, float]:
    """Numerically match CP10 features to trusted saved train/validation artifacts."""
    feature_dir = Path(reference_repo) / "output_csvs" / "processed_features"
    saved_frames = []
    for name in ["geometry_train_wall_context.csv", "geometry_val_wall_context.csv"]:
        path = ensure_cp10_input_path(feature_dir / name)
        columns = ["scenario", "AP_id_raw", "rp_key", *FEATURES_FULL_WALL_CONTEXT]
        saved_frames.append(pd.read_csv(path, usecols=list(dict.fromkeys(columns))))
    saved = pd.concat(saved_frames, ignore_index=True).drop_duplicates(
        ["scenario", "AP_id_raw", "rp_key"]
    )
    observed = identities.loc[
        identities["coordinate_available"].astype(bool),
        ["scenario", "AP_id_raw", "rp_key", *FEATURES_FULL_WALL_CONTEXT],
    ].drop_duplicates(["scenario", "AP_id_raw", "rp_key"])
    merged = saved.merge(
        observed,
        on=["scenario", "AP_id_raw", "rp_key"],
        how="left",
        suffixes=("_saved", "_observed"),
        validate="one_to_one",
    )
    if len(merged) != len(saved) or merged.filter(like="_observed").isna().any().any():
        raise RuntimeError("Trusted feature identities do not match reconstructed CP10 identities")
    differences: dict[str, float] = {}
    for feature in FEATURES_FULL_WALL_CONTEXT:
        maximum = float(
            np.max(
                np.abs(
                    merged[f"{feature}_saved"].to_numpy(dtype=float)
                    - merged[f"{feature}_observed"].to_numpy(dtype=float)
                )
            )
        )
        differences[feature] = maximum
        if maximum > tolerance:
            raise RuntimeError(f"CP10 feature reproduction failed for {feature}: {maximum}")
    return differences


# ============================================================
# Section 4 — Held-out AP likelihood models and probability metrics
# ============================================================

def split_heldout_ap(
    identities: pd.DataFrame,
    scenario: str,
    ap_id: int,
    modality: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Remove the held-out AP from fitting and early stopping, then evaluate it."""
    modality_rows = identities.loc[
        identities["coordinate_available"].astype(bool)
        & identities["modality"].eq(str(modality).upper())
    ].copy()
    heldout = modality_rows["scenario"].eq(str(scenario)) & modality_rows["AP_id_raw"].astype(int).eq(int(ap_id))
    fitting = modality_rows.loc[modality_rows["partition"].eq("train") & ~heldout].reset_index(drop=True)
    early = modality_rows.loc[modality_rows["partition"].eq("validation") & ~heldout].reset_index(drop=True)
    evaluation = modality_rows.loc[modality_rows["partition"].eq("validation") & heldout].reset_index(drop=True)
    if fitting.empty or early.empty or evaluation.empty:
        raise ValueError(f"Unavailable held-out split for {scenario}/AP{ap_id}/{modality}")
    for label, frame in [("fitting", fitting), ("early stopping", early)]:
        leaked = frame["scenario"].eq(str(scenario)) & frame["AP_id_raw"].astype(int).eq(int(ap_id))
        if leaked.any():
            raise RuntimeError(f"Held-out AP leaked into {label}")
    return fitting, early, evaluation


def training_prevalence(fitting: pd.DataFrame) -> float:
    """Maximum-likelihood constant binomial probability from fitting data only."""
    n_total = int(fitting["n_total"].sum())
    if n_total <= 0:
        raise ValueError("Training prevalence denominator is empty")
    return float(fitting["n_success"].sum() / n_total)


def _set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def fit_structured_availability_model(
    fitting: pd.DataFrame,
    early: pd.DataFrame,
    evaluation: pd.DataFrame,
    *,
    features: list[str],
    parameters: dict[str, Any],
    seed: int,
) -> FittedAvailabilityXGB:
    """Fit grouped-binomial XGBoost and predict held-out validation identities."""
    for label, frame in [("fitting", fitting), ("early", early), ("evaluation", evaluation)]:
        missing = [column for column in features + ["empirical_availability", "n_total"] if column not in frame]
        if missing:
            raise ValueError(f"{label} frame lacks columns: {missing}")
    _set_seed(seed)
    model_parameters = dict(parameters)
    model_parameters["random_state"] = int(seed)
    model = XGBRegressor(**model_parameters)
    x_fit = fitting[features].to_numpy(dtype=np.float32)
    x_early = early[features].to_numpy(dtype=np.float32)
    x_evaluation = evaluation[features].to_numpy(dtype=np.float32)
    y_fit = fitting["empirical_availability"].to_numpy(dtype=np.float32)
    y_early = early["empirical_availability"].to_numpy(dtype=np.float32)
    w_fit = fitting["n_total"].to_numpy(dtype=np.float32)
    w_early = early["n_total"].to_numpy(dtype=np.float32)
    for label, values in [
        ("x_fit", x_fit),
        ("x_early", x_early),
        ("x_evaluation", x_evaluation),
        ("y_fit", y_fit),
        ("y_early", y_early),
        ("w_fit", w_fit),
        ("w_early", w_early),
    ]:
        if not np.isfinite(values).all():
            raise RuntimeError(f"Nonfinite structured-model input: {label}")
    model.fit(
        x_fit,
        y_fit,
        sample_weight=w_fit,
        eval_set=[(x_early, y_early)],
        sample_weight_eval_set=[w_early],
        verbose=False,
    )
    history = [float(value) for value in model.evals_result()["validation_0"]["logloss"]]
    if not history:
        raise RuntimeError("XGBoost produced no validation log-loss history")
    best_iteration = int(model.best_iteration)
    probabilities = model.predict(
        x_evaluation,
        iteration_range=(0, best_iteration + 1),
    ).astype(float)
    verify_probabilities(probabilities)
    return FittedAvailabilityXGB(
        model=model,
        probabilities=probabilities,
        validation_log_loss_history=history,
        best_iteration=best_iteration,
        stopping_iteration=len(history) - 1,
        best_validation_log_loss=float(history[best_iteration]),
    )


def verify_probabilities(probabilities: np.ndarray) -> None:
    values = np.asarray(probabilities, dtype=float)
    if not np.isfinite(values).all() or ((values < 0.0) | (values > 1.0)).any():
        raise RuntimeError("Availability predictions are not finite probabilities")


def add_identity_probability_scores(
    evaluation: pd.DataFrame,
    probabilities: np.ndarray,
) -> pd.DataFrame:
    """Calculate normalized binomial loss once per AP-RP identity."""
    output = evaluation[
        [
            "scenario",
            "AP_id_raw",
            "rp_key",
            "modality",
            "partition",
            "RX_x",
            "RX_y",
            "AP_x",
            "AP_y",
            "n_total",
            "n_success",
            "n_unusable",
            "n_raw_no_measurement_sentinel",
            "n_finite_nonpositive",
            "n_nonfinite",
            "empirical_availability",
        ]
    ].copy()
    predicted = np.asarray(probabilities, dtype=float)
    verify_probabilities(predicted)
    if len(predicted) != len(output):
        raise ValueError("Prediction and evaluation identity counts differ")
    observed = output["empirical_availability"].to_numpy(dtype=float)
    output["predicted_availability"] = predicted
    # scipy.special.xlogy preserves the exact Bernoulli/binomial boundary
    # semantics: impossible finite predictions retain infinite log loss.
    output["identity_log_loss"] = -(
        xlogy(observed, predicted) + xlogy(1.0 - observed, 1.0 - predicted)
    )
    output["identity_brier_score"] = (
        observed * (1.0 - predicted) ** 2
        + (1.0 - observed) * predicted**2
    )
    return output


def identity_probability_metrics(scored: pd.DataFrame) -> dict[str, float | int]:
    """Macro-average normalized probability scores across AP-RP identities."""
    if scored.empty:
        raise ValueError("Cannot score an empty AP-RP population")
    return {
        "log_loss": float(scored["identity_log_loss"].mean()),
        "brier_score": float(scored["identity_brier_score"].mean()),
        "calibration_in_the_large": float(
            scored["predicted_availability"].mean()
            - scored["empirical_availability"].mean()
        ),
        "mean_predicted_availability": float(scored["predicted_availability"].mean()),
        "mean_observed_availability": float(scored["empirical_availability"].mean()),
        "n_AP_RP_identities": int(len(scored)),
        "n_total_repetitions": int(scored["n_total"].sum()),
        "n_success_repetitions": int(scored["n_success"].sum()),
    }


# ============================================================
# Section 5 — Existing relocation-generatable LAMS representation
# ============================================================

def _wall_endpoints(wall: dict[str, Any]) -> tuple[tuple[float, float], tuple[float, float]]:
    wall_type = wall.get("type")
    if wall_type == "v":
        return (float(wall["x"]), float(wall["y0"])), (float(wall["x"]), float(wall["y1"]))
    if wall_type == "h":
        return (float(wall["x0"]), float(wall["y"])), (float(wall["x1"]), float(wall["y"]))
    if wall_type == "segment":
        return (float(wall["x0"]), float(wall["y0"])), (float(wall["x1"]), float(wall["y1"]))
    raise ValueError(f"Unsupported LAMS wall type: {wall_type}")


def _floorplan_bounds(record: dict[str, Any], walls: list[dict[str, Any]]) -> tuple[float, float, float, float]:
    outer = record.get("outer_box")
    if isinstance(outer, dict):
        if {"x_min", "y_min", "x_max", "y_max"}.issubset(outer):
            return float(outer["x_min"]), float(outer["y_min"]), float(outer["x_max"]), float(outer["y_max"])
        if {"min_x", "min_y", "max_x", "max_y"}.issubset(outer):
            return float(outer["min_x"]), float(outer["min_y"]), float(outer["max_x"]), float(outer["max_y"])
    points = [point for wall in walls for point in _wall_endpoints(wall)]
    if not points:
        raise RuntimeError("Cannot infer LAMS bounds without walls")
    x_values = [point[0] for point in points]
    y_values = [point[1] for point in points]
    return min(x_values) - 0.5, min(y_values) - 0.5, max(x_values) + 0.5, max(y_values) + 0.5


def _grid_to_pixel(
    x_value: float,
    y_value: float,
    bounds: tuple[float, float, float, float],
) -> tuple[float, float]:
    x_min, _, _, y_max = bounds
    column = (float(x_value) - x_min) / LAMS_RASTER_RES_GRID_UNITS
    row = (y_max - float(y_value)) / LAMS_RASTER_RES_GRID_UNITS
    return float(column), float(row)


def build_lams_raster_registry(vector_path: Path) -> dict[str, dict[str, Any]]:
    """Reproduce the existing semantic raster using legacy grid coordinates."""
    vector_path = ensure_cp10_input_path(vector_path)
    with vector_path.open("r", encoding="utf-8") as handle:
        registry = json.load(handle)
    rasters: dict[str, dict[str, Any]] = {}
    for scenario, record in registry.items():
        walls = list(record.get("walls", []))
        bounds = _floorplan_bounds(record, walls)
        x_min, y_min, x_max, y_max = bounds
        width = int(np.ceil((x_max - x_min) / LAMS_RASTER_RES_GRID_UNITS)) + 1
        height = int(np.ceil((y_max - y_min) / LAMS_RASTER_RES_GRID_UNITS)) + 1
        internal_image = Image.new("L", (width, height), 0)
        external_image = Image.new("L", (width, height), 0)
        internal_draw = ImageDraw.Draw(internal_image)
        external_draw = ImageDraw.Draw(external_image)
        for wall in walls:
            first, second = _wall_endpoints(wall)
            pixel_line = [
                _grid_to_pixel(*first, bounds),
                _grid_to_pixel(*second, bounds),
            ]
            draw = external_draw if str(wall.get("role", "existing")) == "external" else internal_draw
            draw.line(pixel_line, fill=1, width=LAMS_WALL_LINE_WIDTH_PX)
        internal = np.asarray(internal_image, dtype=np.uint8)
        external = np.asarray(external_image, dtype=np.uint8)
        rasters[str(scenario)] = {
            "bounds": bounds,
            "raster": np.stack([internal, external, np.maximum(internal, external)], axis=0),
        }
    return rasters


def generate_lams_image(
    raster: np.ndarray,
    ap_pixel: tuple[float, float],
    rp_pixel: tuple[float, float],
) -> np.ndarray:
    """Apply the repository's fixed AP-to-RP-aligned 40x40 sampling kernel."""
    ap = np.asarray(ap_pixel, dtype=float)
    rp = np.asarray(rp_pixel, dtype=float)
    vector = rp - ap
    distance = float(np.linalg.norm(vector))
    if distance <= 0.0:
        raise ValueError("LAMS is undefined for coincident AP/RP coordinates")
    unit = vector / distance
    normal = np.asarray([-unit[1], unit[0]], dtype=float)
    half_span = 0.5 * LAMS_SPAN_SCALE * distance
    along = np.linspace(0.0, 1.0, LAMS_SIZE)
    offsets = np.linspace(-half_span, half_span, LAMS_SIZE)
    midpoints = ap[None, :] + along[:, None] * vector[None, :]
    points = midpoints[:, None, :] + offsets[None, :, None] * normal[None, None, :]
    columns = points[:, :, 0]
    rows = points[:, :, 1]
    channels = [
        map_coordinates(
            raster[index].astype(float),
            [rows, columns],
            order=0,
            mode="constant",
            cval=0.0,
            prefilter=False,
        ).astype(np.float32)
        for index in range(raster.shape[0])
    ]
    return np.stack(channels, axis=0)


def build_lams_bank(
    identities: pd.DataFrame,
    vector_path: Path,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Generate one deterministic LAMS image per active AP-RP geometry."""
    geometries = (
        identities.loc[
            identities["coordinate_available"].astype(bool),
            ["scenario", "AP_id_raw", "rp_key", "RX_x", "RX_y", "AP_x", "AP_y", "distance"],
        ]
        .drop_duplicates(["scenario", "AP_id_raw", "rp_key"])
        .sort_values(["scenario", "AP_id_raw", "rp_key"])
        .reset_index(drop=True)
    )
    if (geometries["distance"] <= LAMS_MIN_DISTANCE_GRID_UNITS).any():
        bad = geometries.loc[geometries["distance"] <= LAMS_MIN_DISTANCE_GRID_UNITS]
        raise RuntimeError(f"Existing LAMS representation is undefined for {len(bad)} AP-RP identities")
    rasters = build_lams_raster_registry(vector_path)
    bank = np.zeros((len(geometries), 3, LAMS_SIZE, LAMS_SIZE), dtype=np.float32)
    for image_id, row in enumerate(geometries.itertuples(index=False)):
        raster_record = rasters[str(row.scenario)]
        bounds = raster_record["bounds"]
        bank[image_id] = generate_lams_image(
            raster_record["raster"],
            _grid_to_pixel(row.AP_x, row.AP_y, bounds),
            _grid_to_pixel(row.RX_x, row.RX_y, bounds),
        )
    metadata = geometries.copy()
    metadata.insert(0, "image_id", np.arange(len(metadata), dtype=int))
    return bank, metadata


class AvailabilityLAMSDataset(Dataset):
    """Grouped-binomial identities using a shared deterministic image bank."""

    def __init__(
        self,
        bank: np.ndarray,
        image_ids: np.ndarray,
        distance_scaled: np.ndarray,
        availability: np.ndarray,
        n_total: np.ndarray,
    ) -> None:
        self.bank = bank
        self.image_ids = np.asarray(image_ids, dtype=np.int64)
        self.distance = np.asarray(distance_scaled, dtype=np.float32).reshape(-1, 1)
        self.availability = np.asarray(availability, dtype=np.float32)
        self.n_total = np.asarray(n_total, dtype=np.float32)
        lengths = {len(self.image_ids), len(self.distance), len(self.availability), len(self.n_total)}
        if len(lengths) != 1:
            raise ValueError("LAMS dataset arrays have different lengths")

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int):
        return (
            torch.from_numpy(self.bank[self.image_ids[index]]),
            torch.from_numpy(self.distance[index]),
            torch.tensor(self.availability[index]),
            torch.tensor(self.n_total[index]),
        )


class LAMSEncoderNoEarlyPooling(nn.Module):
    """The fixed encoder from the existing AP-Twin LAMS-only CNN."""

    def __init__(self, in_channels: int = 3, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, 8, kernel_size=4, stride=3, padding=0),
            nn.ReLU(),
            nn.Conv2d(8, 8, kernel_size=3, stride=2, padding=0),
            nn.ReLU(),
            nn.Conv2d(8, 8, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 8, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 4, kernel_size=2, stride=2, padding=0),
            nn.ReLU(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Flatten())
        self.conv = nn.Sequential(*layers)
        with torch.no_grad():
            self.out_dim = int(self.conv(torch.zeros(1, in_channels, LAMS_SIZE, LAMS_SIZE)).shape[1])

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.conv(image)


class LAMSOnlyAvailabilityCNN(nn.Module):
    """Existing LAMS-only topology with a Bernoulli logit output."""

    def __init__(self, in_channels: int = 3, dropout: float = 0.0) -> None:
        super().__init__()
        self.encoder = LAMSEncoderNoEarlyPooling(in_channels, dropout)
        layers: list[nn.Module] = [nn.Linear(self.encoder.out_dim + 1, 32), nn.ReLU()]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.extend([nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)])
        self.head = nn.Sequential(*layers)

    def forward(self, image: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(image)
        return self.head(torch.cat([encoded, distance[:, :1]], dim=1)).squeeze(-1)


def _make_lams_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator().manual_seed(int(seed)) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )


@torch.no_grad()
def _predict_lams_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    logits: list[np.ndarray] = []
    for image, distance, _, _ in loader:
        values = model(image.to(device), distance.to(device))
        logits.append(values.detach().cpu().numpy())
    return np.concatenate(logits)


@torch.no_grad()
def _weighted_lams_log_loss(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    numerator = 0.0
    denominator = 0.0
    loss_function = nn.BCEWithLogitsLoss(reduction="none")
    for image, distance, target, weight in loader:
        image = image.to(device)
        distance = distance.to(device)
        target = target.to(device)
        weight = weight.to(device)
        loss = loss_function(model(image, distance), target)
        numerator += float(torch.sum(loss * weight).item())
        denominator += float(torch.sum(weight).item())
    if denominator <= 0.0:
        raise RuntimeError("LAMS validation likelihood has zero denominator")
    return numerator / denominator


def fit_lams_availability_model(
    fitting: pd.DataFrame,
    early: pd.DataFrame,
    evaluation: pd.DataFrame,
    bank: np.ndarray,
    *,
    seed: int,
    settings: dict[str, Any],
) -> FittedAvailabilityCNN:
    """Fit the existing LAMS-only topology under the required binomial likelihood."""
    _set_seed(seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scaler = StandardScaler().fit(fitting[["distance"]].to_numpy(dtype=np.float32))

    def make_dataset(frame: pd.DataFrame) -> AvailabilityLAMSDataset:
        return AvailabilityLAMSDataset(
            bank,
            frame["image_id"].to_numpy(dtype=int),
            scaler.transform(frame[["distance"]].to_numpy(dtype=np.float32)).ravel(),
            frame["empirical_availability"].to_numpy(dtype=np.float32),
            frame["n_total"].to_numpy(dtype=np.float32),
        )

    train_loader = _make_lams_loader(
        make_dataset(fitting), batch_size=int(settings["batch_size"]), shuffle=True, seed=seed
    )
    early_loader = _make_lams_loader(
        make_dataset(early), batch_size=int(settings["batch_size"]), shuffle=False, seed=seed
    )
    evaluation_loader = _make_lams_loader(
        make_dataset(evaluation), batch_size=int(settings["batch_size"]), shuffle=False, seed=seed
    )
    model = LAMSOnlyAvailabilityCNN(dropout=float(settings["dropout"])).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(settings["learning_rate"]),
        weight_decay=float(settings["weight_decay"]),
    )
    loss_function = nn.BCEWithLogitsLoss(reduction="none")
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = np.inf
    best_epoch = 0
    waiting = 0
    history_rows: list[dict[str, Any]] = []

    for epoch in range(1, int(settings["max_epochs"]) + 1):
        model.train()
        numerator = 0.0
        denominator = 0.0
        for image, distance, target, weight in train_loader:
            image = image.to(device)
            distance = distance.to(device)
            target = target.to(device)
            weight = weight.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss_values = loss_function(model(image, distance), target)
            loss = torch.sum(loss_values * weight) / torch.sum(weight)
            loss.backward()
            optimizer.step()
            numerator += float(torch.sum(loss_values.detach() * weight).item())
            denominator += float(torch.sum(weight).item())
        train_loss = numerator / denominator
        validation_loss = _weighted_lams_log_loss(model, early_loader, device)
        improved = validation_loss < best_loss - 1e-8
        if improved:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            waiting = 0
        else:
            waiting += 1
        history_rows.append(
            {
                "epoch": epoch,
                "training_log_loss": train_loss,
                "validation_log_loss": validation_loss,
                "best_validation_log_loss": best_loss,
                "best_epoch": best_epoch,
                "status": "IMPROVED" if improved else "NO_IMPROVE",
            }
        )
        if waiting >= int(settings["patience"]):
            break
    if best_state is None:
        raise RuntimeError("LAMS training produced no best checkpoint")
    model.load_state_dict(best_state)
    probabilities = torch.sigmoid(
        torch.from_numpy(_predict_lams_logits(model, evaluation_loader, device))
    ).numpy().astype(float)
    verify_probabilities(probabilities)
    return FittedAvailabilityCNN(
        model=model.cpu(),
        probabilities=probabilities,
        history=pd.DataFrame(history_rows),
        best_epoch=int(best_epoch),
        stopping_epoch=int(len(history_rows)),
        best_validation_log_loss=float(best_loss),
        distance_mean=float(scaler.mean_[0]),
        distance_scale=float(scaler.scale_[0]),
    )


def attach_lams_ids(frame: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """Attach deterministic image identities without changing the AP-RP population."""
    keys = ["scenario", "AP_id_raw", "rp_key"]
    attached = frame.merge(metadata[keys + ["image_id"]], on=keys, how="left", validate="many_to_one")
    active = attached["coordinate_available"].astype(bool)
    if attached.loc[active, "image_id"].isna().any() or len(attached) != len(frame):
        raise RuntimeError("LAMS identity matching changed the AP-RP population")
    # Coordinate-less APs remain in the availability audit but are not model
    # inputs. Nullable integers preserve that explicit unavailable state.
    attached["image_id"] = attached["image_id"].astype("Int64")
    return attached
