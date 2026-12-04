# ============================================================
# positioning/ap_sensitivity.py
# ------------------------------------------------------------
# Purpose:
# - Remove one scenario-scoped AP from positioning inputs.
# - Compute accuracy changes on the paired successful RP population.
# - Compare measured and AP-Twin sensitivity ranks by scenario and branch.
#
# Scientific protocol:
# - Keep failures separate from positioning error.
# - Rank larger delta_RMSE values as more sensitive (rank 1).
# - Never pool AP ranks across scenarios.
# ============================================================

"""Scientific helpers for individual AP removal sensitivity."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from positioning.metrics import add_positioning_error


PAIR_KEYS = ["scenario", "rp_key"]


def remove_scenario_ap(
    frame: pd.DataFrame,
    scenario: str,
    ap_id_raw: int,
) -> pd.DataFrame:
    """Remove one AP only in its scenario; leave all other inputs unchanged."""
    required = {"scenario", "AP_id_raw"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"AP-removal input is missing columns: {missing}")
    remove = (frame["scenario"].astype(str) == str(scenario)) & (
        pd.to_numeric(frame["AP_id_raw"]) == int(ap_id_raw)
    )
    return frame.loc[~remove].copy().reset_index(drop=True)


def _paired_error_summary(errors: np.ndarray) -> dict[str, float]:
    if len(errors) == 0:
        return {"RMSE_m": np.nan, "median_error_m": np.nan, "P95_error_m": np.nan}
    return {
        "RMSE_m": float(np.sqrt(np.mean(errors**2))),
        "median_error_m": float(np.median(errors)),
        "P95_error_m": float(np.percentile(errors, 95)),
    }


def compute_paired_sensitivity(
    baseline_estimates: pd.DataFrame,
    removed_estimates: pd.DataFrame,
) -> dict[str, float | int]:
    """Compare baseline and ablation only where both estimates succeed."""
    for name, frame in [
        ("baseline", baseline_estimates),
        ("removed", removed_estimates),
    ]:
        if frame.duplicated(PAIR_KEYS).any():
            raise RuntimeError(f"{name} estimates contain duplicate RP keys")

    baseline = add_positioning_error(baseline_estimates)[
        PAIR_KEYS + ["success", "positioning_error_m"]
    ]
    removed = add_positioning_error(removed_estimates)[
        PAIR_KEYS + ["success", "positioning_error_m"]
    ]
    paired = baseline.merge(
        removed,
        on=PAIR_KEYS,
        how="outer",
        suffixes=("_baseline", "_removed"),
        validate="one_to_one",
        indicator=True,
    )
    if set(paired["_merge"].unique()) != {"both"}:
        counts = paired["_merge"].value_counts().to_dict()
        raise RuntimeError(f"Baseline/removed RP populations differ: {counts}")

    baseline_success = paired["success_baseline"].astype(bool)
    removed_success = paired["success_removed"].astype(bool)
    both_success = baseline_success & removed_success
    newly_failed = baseline_success & ~removed_success

    baseline_errors = paired.loc[
        both_success, "positioning_error_m_baseline"
    ].to_numpy(dtype=float)
    removed_errors = paired.loc[
        both_success, "positioning_error_m_removed"
    ].to_numpy(dtype=float)
    baseline_metrics = _paired_error_summary(baseline_errors)
    removed_metrics = _paired_error_summary(removed_errors)

    return {
        "n_total_rps": int(len(paired)),
        "n_baseline_success": int(baseline_success.sum()),
        "n_removed_success": int(removed_success.sum()),
        "n_paired_success": int(both_success.sum()),
        "n_newly_failed_rps": int(newly_failed.sum()),
        "baseline_paired_RMSE_m": baseline_metrics["RMSE_m"],
        "removed_paired_RMSE_m": removed_metrics["RMSE_m"],
        "delta_RMSE_m": removed_metrics["RMSE_m"] - baseline_metrics["RMSE_m"],
        "baseline_paired_median_error_m": baseline_metrics["median_error_m"],
        "removed_paired_median_error_m": removed_metrics["median_error_m"],
        "delta_median_error_m": (
            removed_metrics["median_error_m"] - baseline_metrics["median_error_m"]
        ),
        "baseline_paired_P95_error_m": baseline_metrics["P95_error_m"],
        "removed_paired_P95_error_m": removed_metrics["P95_error_m"],
        "delta_P95_error_m": (
            removed_metrics["P95_error_m"] - baseline_metrics["P95_error_m"]
        ),
    }


def compare_sensitivity_rankings(
    measured: pd.DataFrame,
    twin: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-AP comparison and within-scenario/branch Spearman agreement."""
    identity = ["scenario", "branch", "AP_id_raw"]
    value_columns = ["delta_RMSE_m", "n_paired_success", "n_newly_failed_rps"]
    comparison = measured[identity + value_columns].merge(
        twin[identity + value_columns],
        on=identity,
        how="outer",
        suffixes=("_measured", "_twin"),
        validate="one_to_one",
        indicator=True,
    )
    if set(comparison["_merge"].unique()) != {"both"}:
        counts = comparison["_merge"].value_counts().to_dict()
        raise RuntimeError(f"Measured/twin AP inventories differ: {counts}")
    comparison = comparison.drop(columns="_merge")
    comparison["twin_minus_measured_delta_RMSE_m"] = (
        comparison["delta_RMSE_m_twin"] - comparison["delta_RMSE_m_measured"]
    )
    comparison["measured_ap_rank"] = comparison.groupby(
        ["scenario", "branch"], sort=False
    )["delta_RMSE_m_measured"].rank(method="average", ascending=False)
    comparison["twin_ap_rank"] = comparison.groupby(
        ["scenario", "branch"], sort=False
    )["delta_RMSE_m_twin"].rank(method="average", ascending=False)

    agreement_rows: list[dict] = []
    for (scenario, branch), group in comparison.groupby(
        ["scenario", "branch"], sort=True
    ):
        finite = np.isfinite(group["delta_RMSE_m_measured"]) & np.isfinite(
            group["delta_RMSE_m_twin"]
        )
        values = group.loc[finite]
        n_used = int(len(values))
        if n_used < 2:
            rho = np.nan
            status = "undefined_fewer_than_two_finite_aps"
        elif (
            values["delta_RMSE_m_measured"].nunique() < 2
            or values["delta_RMSE_m_twin"].nunique() < 2
        ):
            rho = np.nan
            status = "undefined_constant_sensitivity"
        else:
            rho = float(
                spearmanr(
                    values["delta_RMSE_m_measured"],
                    values["delta_RMSE_m_twin"],
                ).statistic
            )
            status = "defined"
        agreement_rows.append(
            {
                "scenario": scenario,
                "branch": branch,
                "n_aps_total": int(len(group)),
                "n_aps_used": n_used,
                "spearman_rho": rho,
                "status": status,
            }
        )

    return (
        comparison.sort_values(identity).reset_index(drop=True),
        pd.DataFrame(agreement_rows).sort_values(["scenario", "branch"]).reset_index(
            drop=True
        ),
    )
