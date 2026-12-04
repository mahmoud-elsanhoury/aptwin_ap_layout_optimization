# ============================================================
# positioning/metrics.py
# ------------------------------------------------------------
# Purpose:
# - Compute transparent positioning-error and failure summaries.
#
# Scientific protocol:
# - Keep per-scenario and scenario-macro aggregation explicit.
# - Never replace failed estimates with an artificial error.
# ============================================================

"""Positioning error and failure summaries used for CP1 selection."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_positioning_error(estimates: pd.DataFrame) -> pd.DataFrame:
    out = estimates.copy()
    finite = (
        out["success"].astype(bool)
        & np.isfinite(out["estimate_x_m"])
        & np.isfinite(out["estimate_y_m"])
    )
    out["success"] = finite
    out["positioning_error_m"] = np.nan
    out.loc[finite, "positioning_error_m"] = np.sqrt(
        (out.loc[finite, "estimate_x_m"] - out.loc[finite, "true_x_m"]) ** 2
        + (out.loc[finite, "estimate_y_m"] - out.loc[finite, "true_y_m"]) ** 2
    )
    return out


def _error_metrics(group: pd.DataFrame) -> dict:
    errors = group.loc[group["success"], "positioning_error_m"].to_numpy(dtype=float)
    n_total = int(len(group))
    n_success = int(len(errors))
    n_failed = n_total - n_success
    return {
        "n_total": n_total,
        "n_success": n_success,
        "n_failed": n_failed,
        "failure_rate": n_failed / n_total if n_total else np.nan,
        "RMSE_m": float(np.sqrt(np.mean(errors**2))) if n_success else np.nan,
        "median_error_m": float(np.median(errors)) if n_success else np.nan,
        "P95_error_m": float(np.percentile(errors, 95)) if n_success else np.nan,
    }


def summarize_positioning(estimates: pd.DataFrame, **labels) -> pd.DataFrame:
    enriched = add_positioning_error(estimates)
    rows: list[dict] = []
    for scenario, group in enriched.groupby("scenario", sort=True):
        rows.append({"scope": "scenario", "scenario": scenario, **labels, **_error_metrics(group)})
    scenario_rows = pd.DataFrame(rows)
    if scenario_rows.empty:
        raise ValueError("No positioning estimates to summarize")
    pooled = _error_metrics(enriched)
    macro = {
        "scope": "scenario_macro",
        "scenario": "ALL",
        **labels,
        "n_total": pooled["n_total"],
        "n_success": pooled["n_success"],
        "n_failed": pooled["n_failed"],
        "failure_rate": float(scenario_rows["failure_rate"].mean()),
        "RMSE_m": float(scenario_rows["RMSE_m"].mean()),
        "median_error_m": float(scenario_rows["median_error_m"].mean()),
        "P95_error_m": float(scenario_rows["P95_error_m"].mean()),
    }
    return pd.concat([scenario_rows, pd.DataFrame([macro])], ignore_index=True)


def macro_row(summary: pd.DataFrame) -> pd.Series:
    rows = summary.loc[summary["scope"] == "scenario_macro"]
    if len(rows) != 1:
        raise ValueError("Expected exactly one scenario-macro row")
    return rows.iloc[0]
