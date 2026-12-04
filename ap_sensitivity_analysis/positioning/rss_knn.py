# ============================================================
# positioning/rss_knn.py
# ------------------------------------------------------------
# Purpose:
# - Implement the two specified RSS fingerprinting candidates.
#
# Scientific protocol:
# - Compare fingerprints by RMSE over common APs only.
# - Never impute missing RSS values.
# ============================================================

"""RSS KNN and inverse-distance weighted KNN fingerprinting.

The variable common-AP population is pair-specific, so a standard fixed-width
nearest-neighbour estimator cannot express the specified distance without
imputation.  The small custom neighbor calculation keeps that rule explicit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fingerprint:
    scenario: str
    rp_key: str
    position_m: np.ndarray
    rss_by_ap: dict[int, float]


def common_ap_rmse(reference: dict[int, float], query: dict[int, float]) -> tuple[float, int]:
    """Return RSS RMSE over common APs only; return infinity if none exist."""
    common = sorted(set(reference).intersection(query))
    if not common:
        return float("inf"), 0
    differences = np.asarray([reference[ap] - query[ap] for ap in common], dtype=float)
    return float(np.sqrt(np.mean(differences**2))), len(common)


def _to_fingerprints(frame: pd.DataFrame) -> list[Fingerprint]:
    fingerprints: list[Fingerprint] = []
    for (scenario, rp_key), group in frame.groupby(["scenario", "rp_key"], sort=True):
        positions = group[["RP_x_m", "RP_y_m"]].drop_duplicates().to_numpy(dtype=float)
        if len(positions) != 1:
            raise RuntimeError(f"Inconsistent position for {rp_key}")
        rss = dict(
            zip(
                group["AP_id_raw"].astype(int),
                group["RSS_dBm"].astype(float),
                strict=True,
            )
        )
        fingerprints.append(Fingerprint(str(scenario), str(rp_key), positions[0], rss))
    return fingerprints


def build_neighbour_registry(
    reference_frame: pd.DataFrame, query_frame: pd.DataFrame
) -> list[dict]:
    """Precompute ordered comparable reference fingerprints for every query."""
    references = _to_fingerprints(reference_frame)
    queries = _to_fingerprints(query_frame)
    references_by_scenario: dict[str, list[Fingerprint]] = {}
    for reference in references:
        references_by_scenario.setdefault(reference.scenario, []).append(reference)

    registry: list[dict] = []
    for query in queries:
        neighbours = []
        for reference in references_by_scenario.get(query.scenario, []):
            distance, common_count = common_ap_rmse(reference.rss_by_ap, query.rss_by_ap)
            if np.isfinite(distance):
                neighbours.append(
                    {
                        "rp_key": reference.rp_key,
                        "position_m": reference.position_m,
                        "distance": distance,
                        "n_common_aps": common_count,
                    }
                )
        neighbours.sort(key=lambda item: (item["distance"], item["rp_key"]))
        registry.append(
            {
                "scenario": query.scenario,
                "rp_key": query.rp_key,
                "true_position_m": query.position_m,
                "n_query_aps": len(query.rss_by_ap),
                "neighbours": neighbours,
            }
        )
    return registry


def estimate_from_registry(registry: list[dict], k: int, weighted: bool) -> pd.DataFrame:
    if k < 1:
        raise ValueError("k must be at least 1")
    rows: list[dict] = []
    method = "weighted_knn" if weighted else "knn"
    for query in registry:
        selected = query["neighbours"][: min(k, len(query["neighbours"]))]
        success = bool(selected)
        estimate = np.array([np.nan, np.nan], dtype=float)
        reason = ""
        if not selected:
            reason = "no_common_ap_reference"
        else:
            positions = np.vstack([item["position_m"] for item in selected])
            distances = np.asarray([item["distance"] for item in selected], dtype=float)
            if weighted:
                zero_mask = distances == 0.0
                if zero_mask.any():
                    estimate = positions[zero_mask].mean(axis=0)
                else:
                    weights = 1.0 / distances
                    estimate = np.average(positions, axis=0, weights=weights)
            else:
                estimate = positions.mean(axis=0)
            success = bool(np.isfinite(estimate).all())
            if not success:
                reason = "nonfinite_estimate"

        rows.append(
            {
                "scenario": query["scenario"],
                "rp_key": query["rp_key"],
                "true_x_m": float(query["true_position_m"][0]),
                "true_y_m": float(query["true_position_m"][1]),
                "estimate_x_m": float(estimate[0]),
                "estimate_y_m": float(estimate[1]),
                "success": success,
                "failure_reason": reason,
                "method": method,
                "k": int(k),
                "n_query_aps": int(query["n_query_aps"]),
                "n_comparable_references": int(len(query["neighbours"])),
                "effective_k": int(len(selected)),
                "nearest_rss_rmse_db": (
                    float(selected[0]["distance"]) if selected else np.nan
                ),
                "nearest_common_ap_count": (
                    int(selected[0]["n_common_aps"]) if selected else 0
                ),
            }
        )
    return pd.DataFrame(rows)
