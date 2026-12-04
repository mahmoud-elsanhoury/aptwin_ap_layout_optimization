# ============================================================
# planning/relocation_validation_selection.py
# ------------------------------------------------------------
# Purpose:
# - Freeze the validation-side virtual candidate support identified in CP8.
# - Recompute relocation-compatible features at one candidate coordinate.
# - Evaluate and select candidates using only frozen hybrid RMSE.
#
# Scientific protocol:
# - Candidate coordinates are the complete train/validation RP support.
# - They are virtual floorplan-supported coordinates, not mounting locations.
# - Candidate outcomes never change the RP population or candidate inventory.
# ============================================================

"""Scientific helpers for CP8 validation-side relocation selection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from positioning.metrics import add_positioning_error
from positioning.relocation_compatible_validation import (
    FEATURES_RELOCATION_COMPATIBLE,
    compute_relocation_compatible_features,
)


SEEDS = [11, 22, 33, 44, 55]


def build_frozen_candidate_inventory(
    train_rps: pd.DataFrame,
    validation_rps: pd.DataFrame,
    ap_selection: list[dict[str, Any]],
    expected_support: dict[str, dict[str, float | int]],
) -> pd.DataFrame:
    """Build the exact finite RP-support domain audited in CP8."""
    support = pd.concat(
        [
            train_rps[
                [
                    "scenario",
                    "rp_key",
                    "RX_x",
                    "RX_y",
                    "split",
                    "scale_m_per_grid_unit",
                ]
            ],
            validation_rps[
                [
                    "scenario",
                    "rp_key",
                    "RX_x",
                    "RX_y",
                    "split",
                    "scale_m_per_grid_unit",
                ]
            ],
        ],
        ignore_index=True,
    )
    selection_by_scenario = {
        str(item["scenario"]): item for item in ap_selection
    }
    rows: list[dict[str, Any]] = []
    for scenario, group in support.groupby("scenario", sort=True):
        scenario = str(scenario)
        if scenario not in selection_by_scenario:
            raise RuntimeError(f"No frozen AP-selection record for {scenario}")
        scales = group["scale_m_per_grid_unit"].drop_duplicates()
        if len(scales) != 1:
            raise RuntimeError(f"Candidate support has inconsistent scale: {scenario}")
        scale = float(scales.iloc[0])
        coordinates = (
            group.groupby(["RX_x", "RX_y"], as_index=False, sort=True)
            .agg(
                source_splits=(
                    "split",
                    lambda values: ";".join(sorted(set(map(str, values)))),
                ),
                source_rp_keys=(
                    "rp_key",
                    lambda values: ";".join(sorted(set(map(str, values)))),
                ),
            )
            .sort_values(["RX_x", "RX_y"], kind="stable")
            .reset_index(drop=True)
        )
        expected = expected_support[scenario]
        observed = {
            "count": int(len(coordinates)),
            "x_min": float(coordinates["RX_x"].min()),
            "x_max": float(coordinates["RX_x"].max()),
            "y_min": float(coordinates["RX_y"].min()),
            "y_max": float(coordinates["RX_y"].max()),
        }
        if observed != expected:
            raise RuntimeError(
                f"Candidate support differs from the CP8 audit for {scenario}: "
                f"{observed} != {expected}"
            )
        selection = selection_by_scenario[scenario]
        selected_ap = selection.get("AP_id_raw")
        for index, candidate in enumerate(coordinates.itertuples(index=False), 1):
            rows.append(
                {
                    "scenario": scenario,
                    "candidate_id": f"{scenario}_C{index:04d}",
                    "candidate_x_grid": float(candidate.RX_x),
                    "candidate_y_grid": float(candidate.RX_y),
                    "candidate_x_m": float(candidate.RX_x) * scale,
                    "candidate_y_m": float(candidate.RX_y) * scale,
                    "scale_m_per_grid_unit": scale,
                    "support_source_splits": str(candidate.source_splits),
                    "support_source_rp_keys": str(candidate.source_rp_keys),
                    "virtual_location_interpretation": (
                        "floorplan_supported_not_physical_mounting_feasibility"
                    ),
                    "AP_selection_status": str(selection["status"]),
                    "selected_AP_id": (
                        int(selected_ap) if selected_ap is not None else np.nan
                    ),
                    "candidate_evaluation_authorized": selected_ap is not None,
                }
            )
    inventory = pd.DataFrame(rows).sort_values(
        ["scenario", "candidate_id"],
        kind="stable",
    ).reset_index(drop=True)
    if inventory.duplicated(["scenario", "candidate_x_grid", "candidate_y_grid"]).any():
        raise RuntimeError("Frozen candidate inventory contains duplicate coordinates")
    return inventory


def verify_no_candidate_existing_ap_overlap(
    inventory: pd.DataFrame,
    measured_links: pd.DataFrame,
) -> None:
    """Reproduce CP8's finding that no support point is an existing AP location."""
    ap_coordinates = set(
        (
            str(row.scenario),
            float(row.AP_x),
            float(row.AP_y),
        )
        for row in measured_links[
            ["scenario", "AP_x", "AP_y"]
        ].drop_duplicates().itertuples(index=False)
    )
    candidate_coordinates = set(
        (
            str(row.scenario),
            float(row.candidate_x_grid),
            float(row.candidate_y_grid),
        )
        for row in inventory.itertuples(index=False)
    )
    overlap = sorted(ap_coordinates.intersection(candidate_coordinates))
    if overlap:
        raise RuntimeError(f"Candidate support unexpectedly overlaps APs: {overlap}")


def relocate_observed_links(
    observed_links: pd.DataFrame,
    *,
    candidate_x_grid: float,
    candidate_y_grid: float,
    walls_by_scenario: dict,
) -> pd.DataFrame:
    """Recompute all CP8A features for one AP at one virtual coordinate."""
    if observed_links.empty:
        raise ValueError("Observed relocation link template is empty")
    scenarios = observed_links["scenario"].astype(str).unique()
    scales = observed_links["scale_m_per_grid_unit"].astype(float).unique()
    if len(scenarios) != 1 or len(scales) != 1:
        raise RuntimeError("Relocation template must contain one scenario and scale")
    relocated = observed_links.copy()
    relocated["AP_x"] = float(candidate_x_grid)
    relocated["AP_y"] = float(candidate_y_grid)
    relocated["AP_x_m"] = float(candidate_x_grid) * float(scales[0])
    relocated["AP_y_m"] = float(candidate_y_grid) * float(scales[0])
    recomputed = compute_relocation_compatible_features(
        relocated,
        walls_by_scenario,
    )
    for feature in FEATURES_RELOCATION_COMPATIBLE:
        relocated[feature] = recomputed[feature].to_numpy()
    if not np.isfinite(
        relocated[FEATURES_RELOCATION_COMPATIBLE].to_numpy(dtype=float)
    ).all():
        raise RuntimeError("Candidate feature generation produced nonfinite values")
    return relocated


def evaluate_on_frozen_population(
    estimates: pd.DataFrame,
    frozen_rp_keys: set[str],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Compute RMSE only if every frozen-population position succeeds."""
    enriched = add_positioning_error(estimates)
    selected = enriched.loc[enriched["rp_key"].isin(frozen_rp_keys)].copy()
    if len(selected) != len(frozen_rp_keys):
        raise RuntimeError("Candidate estimate RP domain misses frozen-population RPs")
    if set(selected["rp_key"].astype(str)) != set(map(str, frozen_rp_keys)):
        raise RuntimeError("Candidate estimate RP identities differ from frozen population")
    successes = selected["success"].astype(bool)
    failures = selected.loc[~successes].copy()
    n_failed = int((~successes).sum())
    if n_failed:
        rmse = np.nan
        status = "unavailable_failure_on_frozen_population"
    else:
        errors = selected["positioning_error_m"].to_numpy(dtype=float)
        rmse = float(np.sqrt(np.mean(errors**2)))
        status = "defined"
    metrics = {
        "n_frozen_population_RPs": int(len(frozen_rp_keys)),
        "n_successful_RPs": int(successes.sum()),
        "n_failed_RPs": n_failed,
        "RMSE_m": rmse,
        "status": status,
    }
    return metrics, selected.reset_index(drop=True), failures.reset_index(drop=True)


def aggregate_candidate_repetitions(
    per_seed: pd.DataFrame,
    *,
    required_seeds: list[int] = SEEDS,
) -> pd.DataFrame:
    """Apply the frozen all-seed mean and sample-SD reporting convention."""
    rows: list[dict[str, Any]] = []
    for keys, group in per_seed.groupby(
        ["scenario", "candidate_id"],
        sort=True,
    ):
        scenario, candidate_id = keys
        observed_seeds = sorted(group["seed"].astype(int).tolist())
        all_defined = (
            observed_seeds == list(required_seeds)
            and (group["status"] == "defined").all()
            and np.isfinite(group["RMSE_m"]).all()
        )
        values = group["RMSE_m"].to_numpy(dtype=float) if all_defined else np.array([])
        rows.append(
            {
                "scenario": str(scenario),
                "candidate_id": str(candidate_id),
                "candidate_x_grid": float(group["candidate_x_grid"].iloc[0]),
                "candidate_y_grid": float(group["candidate_y_grid"].iloc[0]),
                "candidate_x_m": float(group["candidate_x_m"].iloc[0]),
                "candidate_y_m": float(group["candidate_y_m"].iloc[0]),
                "n_seeds_required": int(len(required_seeds)),
                "n_seeds_defined": int((group["status"] == "defined").sum()),
                "n_failed_RPs_across_seeds": int(group["n_failed_RPs"].sum()),
                "RMSE_m_mean": float(values.mean()) if len(values) else np.nan,
                "RMSE_m_std": (
                    float(values.std(ddof=1)) if len(values) > 1 else np.nan
                ),
                "status": "defined" if all_defined else "unavailable",
            }
        )
    return pd.DataFrame(rows)


def freeze_validation_decisions(
    candidate_summary: pd.DataFrame,
    control_summary: pd.DataFrame,
    ap_selection: list[dict[str, Any]],
) -> pd.DataFrame:
    """Apply strict unique-minimum and twin-origin improvement rules."""
    rows: list[dict[str, Any]] = []
    for selection in ap_selection:
        scenario = str(selection["scenario"])
        base: dict[str, Any] = {
            "scenario": scenario,
            "AP_selection_status": str(selection["status"]),
            "selected_AP_id": selection.get("AP_id_raw", np.nan),
            "validation_decision": "no_validation_selected_relocation",
            "decision_status": "unavailable_AP_selection",
            "selected_candidate_id": None,
            "selected_candidate_x_grid": np.nan,
            "selected_candidate_y_grid": np.nan,
            "selected_candidate_x_m": np.nan,
            "selected_candidate_y_m": np.nan,
            "selected_candidate_RMSE_m_mean": np.nan,
            "selected_candidate_RMSE_m_std": np.nan,
            "candidate_minus_twin_origin_RMSE_m": np.nan,
        }
        measured = control_summary.loc[
            (control_summary["scenario"] == scenario)
            & (control_summary["control"] == "measured_status_quo")
        ]
        origin = control_summary.loc[
            (control_summary["scenario"] == scenario)
            & (control_summary["control"] == "twin_origin")
        ]
        base["measured_status_quo_RMSE_m"] = (
            float(measured["RMSE_m_mean"].iloc[0]) if len(measured) else np.nan
        )
        base["twin_origin_RMSE_m_mean"] = (
            float(origin["RMSE_m_mean"].iloc[0]) if len(origin) else np.nan
        )
        base["twin_origin_RMSE_m_std"] = (
            float(origin["RMSE_m_std"].iloc[0]) if len(origin) else np.nan
        )
        base["twin_origin_minus_measured_status_quo_RMSE_m"] = (
            base["twin_origin_RMSE_m_mean"]
            - base["measured_status_quo_RMSE_m"]
        )
        if selection.get("AP_id_raw") is None:
            rows.append(base)
            continue
        candidates = candidate_summary.loc[
            (candidate_summary["scenario"] == scenario)
            & (candidate_summary["status"] == "defined")
            & np.isfinite(candidate_summary["RMSE_m_mean"])
        ].copy()
        if candidates.empty:
            base["decision_status"] = "unavailable_no_defined_candidates"
            rows.append(base)
            continue
        minimum = float(candidates["RMSE_m_mean"].min())
        best = candidates.loc[candidates["RMSE_m_mean"] == minimum]
        if len(best) != 1:
            base["decision_status"] = "no_relocation_genuine_minimum_tie"
            rows.append(base)
            continue
        winner = best.iloc[0]
        if not np.isfinite(base["twin_origin_RMSE_m_mean"]):
            base["decision_status"] = "unavailable_twin_origin"
            rows.append(base)
            continue
        if minimum >= float(base["twin_origin_RMSE_m_mean"]):
            base["decision_status"] = "no_relocation_no_candidate_improves_origin"
            rows.append(base)
            continue
        base.update(
            {
                "validation_decision": "validation_selected_virtual_relocation",
                "decision_status": "selected_unique_defined_improvement",
                "selected_candidate_id": str(winner["candidate_id"]),
                "selected_candidate_x_grid": float(winner["candidate_x_grid"]),
                "selected_candidate_y_grid": float(winner["candidate_y_grid"]),
                "selected_candidate_x_m": float(winner["candidate_x_m"]),
                "selected_candidate_y_m": float(winner["candidate_y_m"]),
                "selected_candidate_RMSE_m_mean": float(winner["RMSE_m_mean"]),
                "selected_candidate_RMSE_m_std": float(winner["RMSE_m_std"]),
                "candidate_minus_twin_origin_RMSE_m": (
                    minimum - float(base["twin_origin_RMSE_m_mean"])
                ),
            }
        )
        rows.append(base)
    return pd.DataFrame(rows)
