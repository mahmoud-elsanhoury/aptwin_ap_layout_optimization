# ============================================================
# positioning/relocation_compatible_validation.py
# ------------------------------------------------------------
# Purpose:
# - Generate the wall-context XGBoost features that remain computable at an
#   arbitrary virtual AP coordinate after removing raw LOS inputs.
# - Verify those features against the original saved train/validation tables.
#
# Scientific protocol:
# - Inputs are limited to scenario and AP/RP grid coordinates.
# - No AP identity, RSS, RTT, raw LOS, or deployment annotation is consumed.
# - Original grid-coordinate feature semantics are preserved for AP-Twin.
# ============================================================

"""Relocation-compatible feature and fixed-population validation helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point
from xgboost import Booster, DMatrix

from positioning.unseen_ap_validation import positioning_prediction_validity_mask


FEATURES_RELOCATION_COMPATIBLE = [
    "RX_x",
    "RX_y",
    "AP_x",
    "AP_y",
    "dx",
    "dy",
    "distance",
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

REMOVED_RAW_LOS_FEATURES = ["LOS_flag", "LOS_known"]
FEATURE_INPUT_COLUMNS = ["scenario", "RX_x", "RX_y", "AP_x", "AP_y"]
NO_WALL_DISTANCE = 999.0
NEAR_WALL_RADIUS_GRID_UNITS = 1.0
ENDPOINT_EPS = 1e-6
MODEL_SOURCE = "CP8A_relocation_compatible_heldout_AP_model"


def _wall_to_linestring(wall: dict[str, Any]) -> LineString:
    wall_type = wall.get("type")
    if wall_type == "v":
        points = [(wall["x"], wall["y0"]), (wall["x"], wall["y1"])]
    elif wall_type == "h":
        points = [(wall["x0"], wall["y"]), (wall["x1"], wall["y"])]
    elif wall_type == "segment":
        points = [(wall["x0"], wall["y0"]), (wall["x1"], wall["y1"])]
    else:
        raise ValueError(f"Unsupported vector-wall type: {wall_type}")
    line = LineString([(float(x), float(y)) for x, y in points])
    if line.is_empty or line.length <= 0.0:
        raise ValueError(f"Empty or zero-length vector wall: {wall}")
    return line


def load_wall_geometries(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load vector walls without invoking the original output-writing script."""
    with Path(path).open("r", encoding="utf-8") as handle:
        registry = json.load(handle)
    walls_by_scenario: dict[str, list[dict[str, Any]]] = {}
    for scenario, floorplan in registry.items():
        walls_by_scenario[str(scenario)] = [
            {
                "role": str(wall.get("role", "existing")),
                "geometry": _wall_to_linestring(wall),
            }
            for wall in floorplan.get("walls", [])
        ]
    return walls_by_scenario


def _intersection_points(geometry) -> list[Point]:
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Point":
        return [geometry]
    if geometry.geom_type == "MultiPoint":
        return list(geometry.geoms)
    if geometry.geom_type == "GeometryCollection":
        points: list[Point] = []
        for item in geometry.geoms:
            points.extend(_intersection_points(item))
        return points
    # Collinear overlap is intentionally not counted as a wall crossing,
    # matching the verified original vector-feature implementation.
    return []


def _nearest_wall_distance(
    point: Point,
    walls: list[dict[str, Any]],
    role: str | None,
) -> float:
    selected = walls if role is None else [wall for wall in walls if wall["role"] == role]
    if not selected:
        return NO_WALL_DISTANCE
    return float(min(point.distance(wall["geometry"]) for wall in selected))


def compute_relocation_compatible_features(
    geometries: pd.DataFrame,
    walls_by_scenario: dict[str, list[dict[str, Any]]],
) -> pd.DataFrame:
    """Compute all 19 features from scenario and AP/RP coordinates only."""
    missing = [column for column in FEATURE_INPUT_COLUMNS if column not in geometries]
    if missing:
        raise ValueError(f"Relocation feature inputs are missing columns: {missing}")
    source = geometries[FEATURE_INPUT_COLUMNS].copy()
    if source.isna().any().any():
        raise ValueError("Relocation feature inputs contain missing values")

    rows: list[dict[str, float | int]] = []
    for item in source.itertuples(index=False):
        scenario = str(item.scenario)
        if scenario not in walls_by_scenario:
            raise KeyError(f"No vector floorplan for scenario: {scenario}")
        walls = walls_by_scenario[scenario]
        ap = Point(float(item.AP_x), float(item.AP_y))
        rp = Point(float(item.RX_x), float(item.RX_y))
        dx = float(item.RX_x) - float(item.AP_x)
        dy = float(item.RX_y) - float(item.AP_y)
        distance = float(np.hypot(dx, dy))

        internal_positions: set[float] = set()
        external_positions: set[float] = set()
        if distance > 0.0:
            link = LineString([ap, rp])
            for wall in walls:
                for point in _intersection_points(link.intersection(wall["geometry"])):
                    fraction = float(link.project(point)) / distance
                    if fraction <= ENDPOINT_EPS or fraction >= 1.0 - ENDPOINT_EPS:
                        continue
                    rounded = round(fraction, 6)
                    if wall["role"] == "external":
                        external_positions.add(rounded)
                    else:
                        internal_positions.add(rounded)

        n_internal = len(internal_positions)
        n_external = len(external_positions)
        n_total = n_internal + n_external
        ap_any = _nearest_wall_distance(ap, walls, None)
        ap_external = _nearest_wall_distance(ap, walls, "external")
        ap_internal = _nearest_wall_distance(ap, walls, "internal")
        rp_any = _nearest_wall_distance(rp, walls, None)
        rp_external = _nearest_wall_distance(rp, walls, "external")
        rp_internal = _nearest_wall_distance(rp, walls, "internal")
        rows.append(
            {
                "RX_x": float(item.RX_x),
                "RX_y": float(item.RX_y),
                "AP_x": float(item.AP_x),
                "AP_y": float(item.AP_y),
                "dx": dx,
                "dy": dy,
                "distance": distance,
                "wall_cross_count_total": n_total,
                "wall_cross_count_internal": n_internal,
                "wall_cross_count_external": n_external,
                "obstructed_path": int(n_total > 0),
                "AP_dist_nearest_wall": ap_any,
                "AP_dist_nearest_external_wall": ap_external,
                "AP_dist_nearest_internal_wall": ap_internal,
                "RP_dist_nearest_wall": rp_any,
                "RP_dist_nearest_external_wall": rp_external,
                "RP_dist_nearest_internal_wall": rp_internal,
                "AP_near_wall_1m": int(
                    ap_any <= NEAR_WALL_RADIUS_GRID_UNITS
                ),
                "RP_near_wall_1m": int(
                    rp_any <= NEAR_WALL_RADIUS_GRID_UNITS
                ),
            }
        )
    result = pd.DataFrame(rows, columns=FEATURES_RELOCATION_COMPATIBLE)
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise RuntimeError("Relocation-compatible feature generation is nonfinite")
    return result


def verify_saved_feature_reproduction(
    saved: pd.DataFrame,
    recomputed: pd.DataFrame,
    *,
    tolerance: float = 1e-12,
) -> dict[str, float]:
    """Require exact-order retained features to reproduce saved values."""
    if len(saved) != len(recomputed):
        raise RuntimeError("Saved/recomputed feature row counts differ")
    missing = [column for column in FEATURES_RELOCATION_COMPATIBLE if column not in saved]
    if missing:
        raise ValueError(f"Saved feature table is missing retained columns: {missing}")
    maximum_differences: dict[str, float] = {}
    for column in FEATURES_RELOCATION_COMPATIBLE:
        difference = np.abs(
            saved[column].to_numpy(dtype=float)
            - recomputed[column].to_numpy(dtype=float)
        )
        maximum = float(difference.max()) if len(difference) else 0.0
        maximum_differences[column] = maximum
        if maximum > float(tolerance):
            raise RuntimeError(
                f"Relocation feature mismatch in {column}: {maximum} > {tolerance}"
            )
    return maximum_differences


def predict_observed_heldout_links(
    booster: Booster,
    heldout_links: pd.DataFrame,
    features: list[str],
    *,
    modality: str,
    split: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predict an observed structural domain without copying measured targets."""
    modality = modality.upper()
    target = "RSS_dBm" if modality == "RSS" else "RTT_m"
    if heldout_links.empty:
        raise ValueError("Held-out prediction links are empty")
    matrix = heldout_links[features].to_numpy(dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise RuntimeError("Nonfinite relocation-compatible model feature")
    predictions = booster.predict(DMatrix(matrix)).astype(float)
    finite = np.isfinite(predictions)
    usable = positioning_prediction_validity_mask(modality, predictions)

    identity_columns = [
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
    ]
    structural = heldout_links[identity_columns].copy()
    structural.insert(1, "seed", int(seed))
    structural.insert(2, "split", str(split))
    structural.insert(3, "modality", modality)
    structural["predicted_value"] = predictions
    structural["prediction_finite"] = finite
    structural["positioning_usable"] = usable
    structural["prediction_source"] = MODEL_SOURCE

    # The positioning frame is deliberately constructed without the measured
    # held-out target, making leakage into condition C structurally impossible.
    target_free_columns = [
        column for column in heldout_links.columns if column != target
    ]
    twin = heldout_links.loc[usable, target_free_columns].copy()
    twin[target] = predictions[usable]
    twin[f"{modality}_source"] = MODEL_SOURCE
    if modality == "RTT":
        # Sentinel-valid nonpositive predictions remain documented in the
        # structural output but cannot enter the frozen ranging solver.
        twin["RTT_solver_valid"] = np.isfinite(twin["RTT_m"]) & (
            twin["RTT_m"] > 0.0
        )
    return structural, twin.reset_index(drop=True)


def observed_link_keys(frame: pd.DataFrame) -> set[tuple[str, str, int]]:
    """Return scenario/RP/AP identities for one observed structural domain."""
    return set(
        (str(row.scenario), str(row.rp_key), int(row.AP_id_raw))
        for row in frame[["scenario", "rp_key", "AP_id_raw"]].itertuples(
            index=False
        )
    )


def build_positioning_conditions(
    measured_reference_rss: pd.DataFrame,
    measured_query_rss: pd.DataFrame,
    measured_query_rtt: pd.DataFrame,
    twin_reference_rss: pd.DataFrame,
    twin_query_rss: pd.DataFrame,
    twin_query_rtt: pd.DataFrame,
    *,
    ap_id: int,
) -> tuple[
    dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    dict[str, Any],
]:
    """Build CP8A A/B/C inputs with measured unchanged APs and twin heldout AP."""
    ap_id = int(ap_id)

    def split_measured(
        frame: pd.DataFrame,
        modality: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        heldout = frame["AP_id_raw"].astype(int) == ap_id
        unchanged = frame.loc[~heldout].copy()
        measured_ap = frame.loc[heldout].copy()
        unchanged[f"{modality}_source"] = "measured_unchanged_AP"
        measured_ap[f"{modality}_source"] = "measured_heldout_AP"
        return unchanged, measured_ap

    rss_reference_unchanged, rss_reference_measured = split_measured(
        measured_reference_rss,
        "RSS",
    )
    rss_query_unchanged, rss_query_measured = split_measured(
        measured_query_rss,
        "RSS",
    )
    rtt_query_unchanged, rtt_query_measured = split_measured(
        measured_query_rtt,
        "RTT",
    )
    measured_domains = {
        "reference_RSS": observed_link_keys(rss_reference_measured),
        "query_RSS": observed_link_keys(rss_query_measured),
        "query_RTT": observed_link_keys(rtt_query_measured),
    }
    twin_domains = {
        "reference_RSS": observed_link_keys(twin_reference_rss),
        "query_RSS": observed_link_keys(twin_query_rss),
        "query_RTT": observed_link_keys(twin_query_rtt),
    }
    for label in measured_domains:
        if not twin_domains[label].issubset(measured_domains[label]):
            raise RuntimeError(f"Condition C creates an unobserved {label} link")

    for frame, source_column in [
        (twin_reference_rss, "RSS_source"),
        (twin_query_rss, "RSS_source"),
        (twin_query_rtt, "RTT_source"),
    ]:
        if source_column not in frame or (frame[source_column] != MODEL_SOURCE).any():
            raise RuntimeError("Condition C contains a non-CP8A held-out value")

    def stable_link_order(frame: pd.DataFrame) -> pd.DataFrame:
        # Positioning is set-valued with respect to AP links. A stable order
        # prevents solver roundoff from creating false cross-AP differences in
        # the scientifically identical B condition.
        return frame.sort_values(
            ["scenario", "rp_key", "AP_id_raw"],
            kind="stable",
        ).reset_index(drop=True)

    conditions = {
        "A_removed": (
            stable_link_order(rss_reference_unchanged),
            stable_link_order(rss_query_unchanged),
            stable_link_order(rtt_query_unchanged),
        ),
        "B_measured": (
            stable_link_order(
                pd.concat(
                    [rss_reference_unchanged, rss_reference_measured],
                    ignore_index=True,
                )
            ),
            stable_link_order(
                pd.concat(
                    [rss_query_unchanged, rss_query_measured],
                    ignore_index=True,
                )
            ),
            stable_link_order(
                pd.concat(
                    [rtt_query_unchanged, rtt_query_measured],
                    ignore_index=True,
                )
            ),
        ),
        "C_twin": (
            stable_link_order(
                pd.concat(
                    [rss_reference_unchanged, twin_reference_rss],
                    ignore_index=True,
                )
            ),
            stable_link_order(
                pd.concat(
                    [rss_query_unchanged, twin_query_rss],
                    ignore_index=True,
                )
            ),
            stable_link_order(
                pd.concat(
                    [rtt_query_unchanged, twin_query_rtt],
                    ignore_index=True,
                )
            ),
        ),
    }
    audit = {
        "n_reference_observed_heldout_RSS_links": len(
            measured_domains["reference_RSS"]
        ),
        "n_query_observed_heldout_RSS_links": len(measured_domains["query_RSS"]),
        "n_query_observed_heldout_RTT_links": len(measured_domains["query_RTT"]),
        "n_reference_twin_usable_RSS_links": len(twin_domains["reference_RSS"]),
        "n_query_twin_usable_RSS_links": len(twin_domains["query_RSS"]),
        "n_query_twin_usable_RTT_links": len(twin_domains["query_RTT"]),
        "n_C_measured_heldout_values": 0,
        "n_C_nonmeasured_unchanged_values": 0,
    }
    return conditions, audit
