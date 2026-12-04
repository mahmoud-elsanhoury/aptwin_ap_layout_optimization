# ============================================================
# positioning/pairwise_sensitivity.py
# ------------------------------------------------------------
# Purpose:
# - Enumerate and remove unordered scenario-scoped AP pairs.
# - Compare measured and twin pair-removal sensitivity on a full-RP ranking set.
#
# Scientific protocol:
# - Reuse CP3 AP removal and paired-success delta_RMSE semantics.
# - Exclude failure-causing pairs from ranking only, never from result tables.
# - Preserve exact ties and mathematically undefined comparisons.
# ============================================================

"""Scientific helpers for pairwise AP-removal fidelity."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from positioning.ap_sensitivity import remove_scenario_ap


PAIR_IDENTITY = ["scenario", "branch", "AP_id_1", "AP_id_2"]


def enumerate_unordered_ap_pairs(
    inventory: pd.DataFrame,
    scenario: str,
) -> list[tuple[int, int]]:
    """Return every canonical unordered pair for one scenario."""
    required = {"scenario", "AP_id_raw"}
    missing = sorted(required.difference(inventory.columns))
    if missing:
        raise ValueError(f"AP inventory is missing columns: {missing}")
    ap_ids = sorted(
        pd.to_numeric(
            inventory.loc[inventory["scenario"].astype(str) == str(scenario), "AP_id_raw"]
        )
        .astype(int)
        .unique()
        .tolist()
    )
    return list(combinations(ap_ids, 2))


def remove_scenario_ap_pair(
    frame: pd.DataFrame,
    scenario: str,
    ap_id_1: int,
    ap_id_2: int,
) -> pd.DataFrame:
    """Remove two distinct APs only from their shared scenario."""
    if int(ap_id_1) == int(ap_id_2):
        raise ValueError("An AP-removal pair must contain two distinct APs")
    first, second = sorted((int(ap_id_1), int(ap_id_2)))
    removed = remove_scenario_ap(frame, scenario, first)
    return remove_scenario_ap(removed, scenario, second)


def _format_pair_set(pairs: tuple[tuple[int, int], ...] | None):
    if pairs is None:
        return np.nan
    return ";".join(f"{first}+{second}" for first, second in pairs)


def _highest_pair_set(
    eligible: pd.DataFrame,
    value_column: str,
) -> tuple[tuple[int, int], ...] | None:
    if eligible.empty:
        return None
    maximum = eligible[value_column].max()
    rows = eligible.loc[eligible[value_column] == maximum, ["AP_id_1", "AP_id_2"]]
    return tuple(
        sorted(
            (int(row.AP_id_1), int(row.AP_id_2))
            for row in rows.itertuples(index=False)
        )
    )


def compare_pairwise_sensitivity(
    measured: pd.DataFrame,
    twin: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build per-pair comparison and failure-safe within-scenario rankings."""
    value_columns = [
        "delta_RMSE_m",
        "n_total_rps",
        "n_baseline_success",
        "n_removed_success",
        "n_paired_success",
        "n_newly_failed_rps",
    ]
    comparison = measured[PAIR_IDENTITY + value_columns].merge(
        twin[PAIR_IDENTITY + value_columns],
        on=PAIR_IDENTITY,
        how="outer",
        suffixes=("_measured", "_twin"),
        validate="one_to_one",
        indicator=True,
    )
    if set(comparison["_merge"].unique()) != {"both"}:
        counts = comparison["_merge"].value_counts().to_dict()
        raise RuntimeError(f"Measured/twin AP-pair inventories differ: {counts}")
    comparison = comparison.drop(columns="_merge")

    full_baseline = (
        comparison["n_baseline_success_measured"]
        == comparison["n_total_rps_measured"]
    ) & (
        comparison["n_baseline_success_twin"]
        == comparison["n_total_rps_twin"]
    )
    if not full_baseline.all():
        raise RuntimeError("A CP5 all-AP baseline does not cover its full scenario RP population")
    if not np.array_equal(
        comparison["n_total_rps_measured"].to_numpy(),
        comparison["n_total_rps_twin"].to_numpy(),
    ):
        raise RuntimeError("Measured/twin scenario RP population sizes disagree")

    comparison["ranking_eligible_full_population"] = (
        comparison["n_newly_failed_rps_measured"] == 0
    ) & (comparison["n_newly_failed_rps_twin"] == 0)
    ranked = comparison.loc[comparison["ranking_eligible_full_population"]]
    ranked_full = (
        ranked["n_paired_success_measured"] == ranked["n_total_rps_measured"]
    ) & (ranked["n_paired_success_twin"] == ranked["n_total_rps_twin"])
    if not ranked_full.all():
        raise RuntimeError("A ranked AP pair does not use the full scenario RP population")
    if not (
        np.isfinite(ranked["delta_RMSE_m_measured"]).all()
        and np.isfinite(ranked["delta_RMSE_m_twin"]).all()
    ):
        raise RuntimeError("A ranked AP pair has a nonfinite delta_RMSE")

    summary_rows: list[dict] = []
    for (scenario, branch), group in comparison.groupby(
        ["scenario", "branch"], sort=True
    ):
        eligible = group.loc[group["ranking_eligible_full_population"]].copy()
        n_eligible = int(len(eligible))
        if n_eligible < 2:
            rho = np.nan
            spearman_status = "undefined_insufficient_fewer_than_two_eligible_pairs"
            measured_top = None
            twin_top = None
            top_agreement = np.nan
            top_status = "undefined_insufficient_fewer_than_two_eligible_pairs"
        else:
            measured_top = _highest_pair_set(eligible, "delta_RMSE_m_measured")
            twin_top = _highest_pair_set(eligible, "delta_RMSE_m_twin")
            top_agreement = measured_top == twin_top
            top_status = "defined"
            if (
                eligible["delta_RMSE_m_measured"].nunique() < 2
                or eligible["delta_RMSE_m_twin"].nunique() < 2
            ):
                rho = np.nan
                spearman_status = "undefined_constant_sensitivity"
            else:
                rho = float(
                    spearmanr(
                        eligible["delta_RMSE_m_measured"],
                        eligible["delta_RMSE_m_twin"],
                    ).statistic
                )
                spearman_status = "defined"

        summary_rows.append(
            {
                "scenario": scenario,
                "branch": branch,
                "n_pairs_total": int(len(group)),
                "n_pairs_ranked_full_population": n_eligible,
                "n_failure_causing_pairs_measured": int(
                    (group["n_newly_failed_rps_measured"] > 0).sum()
                ),
                "n_failure_causing_pairs_twin": int(
                    (group["n_newly_failed_rps_twin"] > 0).sum()
                ),
                "newly_failed_rp_pair_outcomes_measured": int(
                    group["n_newly_failed_rps_measured"].sum()
                ),
                "newly_failed_rp_pair_outcomes_twin": int(
                    group["n_newly_failed_rps_twin"].sum()
                ),
                "spearman_rho": rho,
                "spearman_status": spearman_status,
                "measured_highest_impact_AP_pairs": _format_pair_set(measured_top),
                "twin_highest_impact_AP_pairs": _format_pair_set(twin_top),
                "highest_impact_pair_agreement": top_agreement,
                "highest_impact_pair_status": top_status,
            }
        )

    return (
        comparison.sort_values(PAIR_IDENTITY).reset_index(drop=True),
        pd.DataFrame(summary_rows).sort_values(["scenario", "branch"]).reset_index(
            drop=True
        ),
    )
