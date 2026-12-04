# ============================================================
# positioning/heldout_map_synthesis.py
# ------------------------------------------------------------
# Purpose:
# - Build CP7 RSS reference/query conditions from measured links and frozen
#   CP6 held-out-AP model predictions.
# - Compute directly comparable contribution and cross-AP ranking quantities.
#
# Scientific protocol:
# - Condition C predicts the held-out AP at both reference and query links.
# - Condition C keeps every unchanged AP measured.
# - Structural link availability is inherited from measured observed links.
# - Failures remain explicit and receive no artificial error.
# ============================================================

"""Helpers for held-out-AP RSS reference-map synthesis validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from xgboost import Booster, DMatrix

from positioning.metrics import add_positioning_error
from positioning.unseen_ap_validation import (
    estimate_rss_positions_for_population,
    positioning_prediction_validity_mask,
)


CONDITIONS = ["A_removed", "B_measured", "C_twin"]
BRANCHES = ["RSS", "HYBRID"]


def attach_model_features(
    measured: pd.DataFrame,
    joint_geometry: pd.DataFrame,
    features: list[str],
) -> pd.DataFrame:
    """Attach deterministic XGB features to modality-specific measured links."""
    keys = ["scenario", "rp_key", "AP_id_raw"]
    if joint_geometry.duplicated(keys).any():
        raise RuntimeError("Joint-valid geometry features contain duplicate link keys")
    feature_source = joint_geometry[keys + features].copy()
    merged = measured.merge(
        feature_source,
        on=keys,
        how="left",
        validate="one_to_one",
        suffixes=("", "_model_feature"),
        indicator=True,
    )
    if len(merged) != len(measured) or not (merged["_merge"] == "both").all():
        raise RuntimeError("Measured RSS links do not match the model-feature domain")
    merged = merged.drop(columns="_merge")
    for feature in features:
        model_column = f"{feature}_model_feature"
        if model_column in merged.columns:
            measured_values = merged[feature].to_numpy(dtype=float)
            model_values = merged[model_column].to_numpy(dtype=float)
            if not np.allclose(
                measured_values,
                model_values,
                rtol=0.0,
                atol=1e-12,
            ):
                raise RuntimeError(f"Measured/model geometry disagreement: {feature}")
            merged = merged.drop(columns=model_column)
    if not np.isfinite(merged[features].to_numpy(dtype=float)).all():
        raise RuntimeError("Nonfinite model feature in RSS synthesis input")
    return merged


def load_best_booster(model_path: Path, expected_rounds: int) -> Booster:
    """Load one archived CP6 validation-selected boosting prefix."""
    booster = Booster()
    booster.load_model(Path(model_path))
    if booster.num_boosted_rounds() != int(expected_rounds):
        raise RuntimeError(
            f"Saved booster round count mismatch for {model_path}: "
            f"{booster.num_boosted_rounds()} != {expected_rounds}"
        )
    return booster


def predict_rss_links(
    booster: Booster,
    heldout_links: pd.DataFrame,
    features: list[str],
    *,
    split: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predict all observed held-out links and return structural and usable views."""
    if heldout_links.empty:
        raise ValueError("Held-out RSS prediction links are empty")
    matrix = heldout_links[features].to_numpy(dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise RuntimeError("Nonfinite held-out RSS model feature")
    predictions = booster.predict(DMatrix(matrix)).astype(float)
    finite = np.isfinite(predictions)
    usable = positioning_prediction_validity_mask("RSS", predictions)
    structural = heldout_links[
        [
            "scenario",
            "rp_key",
            "AP_id_raw",
            "RP_x_m",
            "RP_y_m",
            "AP_x_m",
            "AP_y_m",
        ]
    ].copy()
    structural.insert(1, "seed", int(seed))
    structural.insert(2, "split", str(split))
    structural["predicted_RSS_dBm"] = predictions
    structural["prediction_finite"] = finite
    structural["positioning_usable"] = usable
    structural["RSS_source"] = "CP6_heldout_AP_model"

    # Deliberately build the positioning frame without copying RSS_dBm from
    # the measured template. This makes measured held-out RSS unavailable to C.
    twin_columns = [
        column for column in heldout_links.columns if column != "RSS_dBm"
    ]
    twin = heldout_links.loc[usable, twin_columns].copy()
    twin["RSS_dBm"] = predictions[usable]
    twin["RSS_source"] = "CP6_heldout_AP_model"
    return structural, twin.reset_index(drop=True)


def build_rss_conditions(
    measured_reference: pd.DataFrame,
    measured_query: pd.DataFrame,
    twin_reference: pd.DataFrame,
    twin_query: pd.DataFrame,
    *,
    ap_id: int,
) -> tuple[dict[str, tuple[pd.DataFrame, pd.DataFrame]], dict[str, Any]]:
    """Build A/B/C while preserving measured unchanged APs and link identity."""
    ap_id = int(ap_id)
    reference_holdout = measured_reference["AP_id_raw"].astype(int) == ap_id
    query_holdout = measured_query["AP_id_raw"].astype(int) == ap_id
    reference_unchanged = measured_reference.loc[~reference_holdout].copy()
    query_unchanged = measured_query.loc[~query_holdout].copy()
    reference_measured_ap = measured_reference.loc[reference_holdout].copy()
    query_measured_ap = measured_query.loc[query_holdout].copy()
    for frame in [reference_unchanged, query_unchanged]:
        frame["RSS_source"] = "measured_unchanged_AP"
    reference_measured_ap["RSS_source"] = "measured_heldout_AP"
    query_measured_ap["RSS_source"] = "measured_heldout_AP"

    keys = ["scenario", "rp_key", "AP_id_raw"]
    reference_measured_keys = set(
        map(tuple, reference_measured_ap[keys].itertuples(index=False, name=None))
    )
    query_measured_keys = set(
        map(tuple, query_measured_ap[keys].itertuples(index=False, name=None))
    )
    reference_twin_keys = set(
        map(tuple, twin_reference[keys].itertuples(index=False, name=None))
    )
    query_twin_keys = set(map(tuple, twin_query[keys].itertuples(index=False, name=None)))
    if not reference_twin_keys.issubset(reference_measured_keys):
        raise RuntimeError("Twin reference contains an unobserved held-out link")
    if not query_twin_keys.issubset(query_measured_keys):
        raise RuntimeError("Twin query contains an unobserved held-out link")
    if (twin_reference["RSS_source"] != "CP6_heldout_AP_model").any():
        raise RuntimeError("Condition C reference contains measured held-out RSS")
    if (twin_query["RSS_source"] != "CP6_heldout_AP_model").any():
        raise RuntimeError("Condition C query contains measured held-out RSS")

    conditions = {
        "A_removed": (
            reference_unchanged.reset_index(drop=True),
            query_unchanged.reset_index(drop=True),
        ),
        "B_measured": (
            pd.concat([reference_unchanged, reference_measured_ap], ignore_index=True),
            pd.concat([query_unchanged, query_measured_ap], ignore_index=True),
        ),
        "C_twin": (
            pd.concat([reference_unchanged, twin_reference], ignore_index=True),
            pd.concat([query_unchanged, twin_query], ignore_index=True),
        ),
    }
    audit = {
        "n_reference_observed_heldout_links": len(reference_measured_keys),
        "n_query_observed_heldout_links": len(query_measured_keys),
        "n_reference_twin_usable_links": len(reference_twin_keys),
        "n_query_twin_usable_links": len(query_twin_keys),
        "reference_usable_link_set_equals_observed": reference_twin_keys
        == reference_measured_keys,
        "query_usable_link_set_equals_observed": query_twin_keys
        == query_measured_keys,
        "n_C_reference_measured_heldout_RSS_rows": int(
            (
                (conditions["C_twin"][0]["AP_id_raw"].astype(int) == ap_id)
                & (conditions["C_twin"][0]["RSS_source"] != "CP6_heldout_AP_model")
            ).sum()
        ),
        "n_C_query_measured_heldout_RSS_rows": int(
            (
                (conditions["C_twin"][1]["AP_id_raw"].astype(int) == ap_id)
                & (conditions["C_twin"][1]["RSS_source"] != "CP6_heldout_AP_model")
            ).sum()
        ),
        "n_C_reference_nonmeasured_unchanged_RSS_rows": int(
            (
                (conditions["C_twin"][0]["AP_id_raw"].astype(int) != ap_id)
                & (conditions["C_twin"][0]["RSS_source"] != "measured_unchanged_AP")
            ).sum()
        ),
        "n_C_query_nonmeasured_unchanged_RSS_rows": int(
            (
                (conditions["C_twin"][1]["AP_id_raw"].astype(int) != ap_id)
                & (conditions["C_twin"][1]["RSS_source"] != "measured_unchanged_AP")
            ).sum()
        ),
    }
    return conditions, audit


def estimate_rss_conditions(
    conditions: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    validation_rps: pd.DataFrame,
    *,
    k: int,
) -> dict[str, pd.DataFrame]:
    """Apply the frozen CP1 RSS estimator identically to A, B, and C."""
    return {
        condition: estimate_rss_positions_for_population(
            reference,
            query,
            validation_rps,
            k=int(k),
        )
        for condition, (reference, query) in conditions.items()
    }


def compare_condition_estimates(
    condition_estimates: dict[str, pd.DataFrame],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute A/B/C contributions on the AP-specific triple-success population."""
    if set(condition_estimates) != set(CONDITIONS):
        raise ValueError("Condition estimate set does not match A/B/C")
    wide: pd.DataFrame | None = None
    saved_frames: list[pd.DataFrame] = []
    for condition in CONDITIONS:
        enriched = add_positioning_error(condition_estimates[condition])
        if enriched.duplicated(["scenario", "rp_key"]).any():
            raise RuntimeError(f"Duplicate positioning RP for {condition}")
        saved = enriched.copy()
        saved.insert(0, "condition", condition)
        saved_frames.append(saved)
        part = enriched[
            ["scenario", "rp_key", "success", "positioning_error_m"]
        ].rename(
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
    for condition in CONDITIONS:
        wide[f"success_{condition}"] = wide[f"success_{condition}"].fillna(False)
        wide[f"success_{condition}"] = wide[f"success_{condition}"].astype(bool)
    common = np.logical_and.reduce(
        [wide[f"success_{condition}"].to_numpy(dtype=bool) for condition in CONDITIONS]
    )
    n_total = int(len(wide))
    n_common = int(common.sum())
    rmses: dict[str, float] = {}
    for condition in CONDITIONS:
        errors = wide.loc[common, f"error_{condition}"].to_numpy(dtype=float)
        rmses[condition] = float(np.sqrt(np.mean(errors**2))) if n_common else np.nan
    status = "defined" if n_common else "unavailable_no_common_successful_RPs"
    metrics = {
        "n_total_RPs": n_total,
        "n_success_A_removed": int(wide["success_A_removed"].sum()),
        "n_success_B_measured": int(wide["success_B_measured"].sum()),
        "n_success_C_twin": int(wide["success_C_twin"].sum()),
        "n_failed_A_removed": n_total - int(wide["success_A_removed"].sum()),
        "n_failed_B_measured": n_total - int(wide["success_B_measured"].sum()),
        "n_failed_C_twin": n_total - int(wide["success_C_twin"].sum()),
        "n_AP_specific_common_successful_RPs": n_common,
        "RMSE_A_removed_m": rmses["A_removed"],
        "RMSE_B_measured_m": rmses["B_measured"],
        "RMSE_C_twin_m": rmses["C_twin"],
        "S_measured_m": rmses["A_removed"] - rmses["B_measured"],
        "S_twin_m": rmses["A_removed"] - rmses["C_twin"],
        "contribution_error_m": rmses["B_measured"] - rmses["C_twin"],
        "status": status,
    }
    return metrics, pd.concat(saved_frames, ignore_index=True)


def fixed_population_membership(estimates: pd.DataFrame) -> pd.DataFrame:
    """Find RPs successful for A/B/C for every AP in a scenario/seed/branch."""
    aps = sorted(estimates["heldout_AP_id"].astype(int).unique().tolist())
    required = len(aps) * len(CONDITIONS)
    rows: list[dict[str, Any]] = []
    for rp_key, group in estimates.groupby("rp_key", sort=True):
        successes = int(group["success"].astype(bool).sum())
        failures = group.loc[~group["success"].astype(bool)].sort_values(
            ["heldout_AP_id", "condition"]
        )
        rows.append(
            {
                "scenario": str(group["scenario"].iloc[0]),
                "seed": int(group["seed"].iloc[0]),
                "branch": str(group["branch"].iloc[0]),
                "rp_key": str(rp_key),
                "n_successful_AP_condition_cases": successes,
                "n_required_AP_condition_cases": required,
                "included_in_fixed_population": successes == required,
                "failure_cases": ";".join(
                    f"AP{int(row.heldout_AP_id)}:{row.condition}"
                    for row in failures.itertuples(index=False)
                ),
            }
        )
    return pd.DataFrame(rows)


def compute_fixed_contributions_and_ranking(
    estimates: pd.DataFrame,
    membership: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Recompute AP contributions and ranks on one cross-AP RP population."""
    common_rps = set(
        membership.loc[membership["included_in_fixed_population"], "rp_key"]
    )
    contribution_rows: list[dict[str, Any]] = []
    for ap_id, ap_frame in estimates.groupby("heldout_AP_id", sort=True):
        rmses: dict[str, float] = {}
        for condition in CONDITIONS:
            condition_rows = ap_frame.loc[
                (ap_frame["condition"] == condition)
                & ap_frame["rp_key"].isin(common_rps)
            ]
            if len(condition_rows) != len(common_rps):
                raise RuntimeError(f"Incomplete fixed population for AP{ap_id}/{condition}")
            if common_rps and not condition_rows["success"].astype(bool).all():
                raise RuntimeError(f"Failed estimate entered fixed population for AP{ap_id}")
            errors = condition_rows["positioning_error_m"].to_numpy(dtype=float)
            rmses[condition] = (
                float(np.sqrt(np.mean(errors**2))) if len(errors) else np.nan
            )
        status = "defined" if common_rps else "unavailable_no_global_common_RPs"
        contribution_rows.append(
            {
                "scenario": str(ap_frame["scenario"].iloc[0]),
                "seed": int(ap_frame["seed"].iloc[0]),
                "branch": str(ap_frame["branch"].iloc[0]),
                "heldout_AP_id": int(ap_id),
                "n_fixed_population_RPs": int(len(common_rps)),
                "RMSE_A_removed_m": rmses["A_removed"],
                "RMSE_B_measured_m": rmses["B_measured"],
                "RMSE_C_twin_m": rmses["C_twin"],
                "S_measured_m": rmses["A_removed"] - rmses["B_measured"],
                "S_twin_m": rmses["A_removed"] - rmses["C_twin"],
                "contribution_error_m": rmses["B_measured"] - rmses["C_twin"],
                "status": status,
            }
        )
    contributions = pd.DataFrame(contribution_rows)
    eligible = (
        (contributions["status"] == "defined")
        & np.isfinite(contributions["S_measured_m"])
        & np.isfinite(contributions["S_twin_m"])
    )
    contributions["ranking_eligible"] = eligible
    contributions["measured_contribution_rank"] = np.nan
    contributions["twin_contribution_rank"] = np.nan
    contributions.loc[eligible, "measured_contribution_rank"] = contributions.loc[
        eligible, "S_measured_m"
    ].rank(method="average", ascending=False)
    contributions.loc[eligible, "twin_contribution_rank"] = contributions.loc[
        eligible, "S_twin_m"
    ].rank(method="average", ascending=False)

    measured = contributions.loc[eligible, "S_measured_m"].to_numpy(dtype=float)
    twin = contributions.loc[eligible, "S_twin_m"].to_numpy(dtype=float)
    if len(measured) < 2:
        rho = np.nan
        rank_status = "undefined_insufficient_APs"
    elif np.all(measured == measured[0]) or np.all(twin == twin[0]):
        rho = np.nan
        rank_status = "undefined_constant_contribution"
    else:
        rho = float(spearmanr(measured, twin).statistic)
        rank_status = "defined" if np.isfinite(rho) else "undefined_nonfinite"
    rank_summary = {
        "scenario": str(estimates["scenario"].iloc[0]),
        "seed": int(estimates["seed"].iloc[0]),
        "branch": str(estimates["branch"].iloc[0]),
        "n_fixed_population_RPs": int(len(common_rps)),
        "n_APs_total": int(len(contributions)),
        "n_APs_used": int(eligible.sum()),
        "spearman_rho": rho,
        "status": rank_status,
    }
    return contributions, rank_summary


def aggregate_contributions(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Summarize fixed-seed contribution values without seed selection."""
    metrics = [
        "RMSE_A_removed_m",
        "RMSE_B_measured_m",
        "RMSE_C_twin_m",
        "S_measured_m",
        "S_twin_m",
        "contribution_error_m",
    ]
    rows: list[dict[str, Any]] = []
    for keys, group in per_seed.groupby(
        ["scenario", "heldout_AP_id", "branch"], sort=True
    ):
        scenario, ap_id, branch = keys
        defined = group.loc[group["status"] == "defined"]
        row: dict[str, Any] = {
            "scenario": scenario,
            "heldout_AP_id": int(ap_id),
            "branch": branch,
            "n_seeds_total": int(group["seed"].nunique()),
            "n_seeds_defined": int(defined["seed"].nunique()),
            "status": "defined" if len(defined) else "unavailable",
        }
        for metric in metrics:
            values = defined[metric].dropna().to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{metric}_std"] = (
                float(values.std(ddof=1))
                if len(values) > 1
                else (0.0 if len(values) else np.nan)
            )
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_rankings(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Summarize scenario/branch Spearman fidelity across fixed seeds."""
    rows: list[dict[str, Any]] = []
    for keys, group in per_seed.groupby(["scenario", "branch"], sort=True):
        scenario, branch = keys
        defined = group.loc[
            (group["status"] == "defined") & np.isfinite(group["spearman_rho"])
        ]
        values = defined["spearman_rho"].to_numpy(dtype=float)
        rows.append(
            {
                "scenario": scenario,
                "branch": branch,
                "n_seeds_total": int(group["seed"].nunique()),
                "n_seeds_defined": int(defined["seed"].nunique()),
                "spearman_rho_mean": float(values.mean()) if len(values) else np.nan,
                "spearman_rho_std": (
                    float(values.std(ddof=1))
                    if len(values) > 1
                    else (0.0 if len(values) else np.nan)
                ),
                "n_fixed_population_RPs_min": int(
                    group["n_fixed_population_RPs"].min()
                ),
                "n_fixed_population_RPs_max": int(
                    group["n_fixed_population_RPs"].max()
                ),
                "n_APs_used_min": int(group["n_APs_used"].min()),
                "n_APs_used_max": int(group["n_APs_used"].max()),
                "status": "defined" if len(values) else "undefined",
            }
        )
    return pd.DataFrame(rows)
