# ============================================================
# positioning/hybrid_fusion.py
# ------------------------------------------------------------
# Purpose:
# - Calibrate the specified late fusion after modality selection.
#
# Scientific protocol:
# - Use measured validation estimates only.
# - Preserve the specified single-modality fallback and total-failure rules.
# ============================================================

"""One validation-calibrated late fusion of frozen RSS and RTT estimates."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from positioning.metrics import macro_row, summarize_positioning


def align_estimates(rss: pd.DataFrame, rtt: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "scenario",
        "rp_key",
        "true_x_m",
        "true_y_m",
        "estimate_x_m",
        "estimate_y_m",
        "success",
    ]
    merged = rss[columns].merge(
        rtt[columns],
        on=["scenario", "rp_key"],
        how="outer",
        suffixes=("_rss", "_rtt"),
        validate="one_to_one",
    )
    for axis in ("x", "y"):
        left = merged[f"true_{axis}_m_rss"]
        right = merged[f"true_{axis}_m_rtt"]
        disagreement = left.notna() & right.notna() & ~np.isclose(left, right)
        if disagreement.any():
            raise RuntimeError("RSS and RTT truth coordinates disagree")
        merged[f"true_{axis}_m"] = left.combine_first(right)
    merged["success_rss"] = merged["success_rss"].fillna(False).astype(bool)
    merged["success_rtt"] = merged["success_rtt"].fillna(False).astype(bool)
    return merged


def fuse_aligned(aligned: pd.DataFrame, alpha: float) -> pd.DataFrame:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    rows: list[dict] = []
    for item in aligned.itertuples(index=False):
        rss_ok = bool(item.success_rss)
        rtt_ok = bool(item.success_rtt)
        if rss_ok and rtt_ok:
            x = alpha * item.estimate_x_m_rss + (1.0 - alpha) * item.estimate_x_m_rtt
            y = alpha * item.estimate_y_m_rss + (1.0 - alpha) * item.estimate_y_m_rtt
            fallback = "both_fused"
            success = True
        elif rss_ok:
            x, y = item.estimate_x_m_rss, item.estimate_y_m_rss
            fallback = "rss_only"
            success = True
        elif rtt_ok:
            x, y = item.estimate_x_m_rtt, item.estimate_y_m_rtt
            fallback = "rtt_only"
            success = True
        else:
            x, y = np.nan, np.nan
            fallback = "neither_failed"
            success = False
        rows.append(
            {
                "scenario": item.scenario,
                "rp_key": item.rp_key,
                "true_x_m": item.true_x_m,
                "true_y_m": item.true_y_m,
                "estimate_x_m": float(x),
                "estimate_y_m": float(y),
                "success": success,
                "failure_reason": "" if success else "both_modalities_failed",
                "fallback": fallback,
                "alpha": float(alpha),
                "method": "late_fusion",
            }
        )
    return pd.DataFrame(rows)


def select_alpha(
    rss: pd.DataFrame,
    rtt: pd.DataFrame,
    *,
    xatol: float,
) -> tuple[float, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    aligned = align_estimates(rss, rtt)
    if not (aligned["success_rss"] & aligned["success_rtt"]).any():
        raise RuntimeError("No validation RP has both modality estimates; alpha is not identifiable")
    evaluations: list[dict] = []

    def objective(alpha: float) -> float:
        estimates = fuse_aligned(aligned, float(alpha))
        summary = summarize_positioning(estimates, method="late_fusion", alpha=float(alpha))
        value = float(macro_row(summary)["RMSE_m"])
        evaluations.append({"alpha": float(alpha), "scenario_macro_RMSE_m": value})
        return value

    result = minimize_scalar(
        objective,
        bounds=(0.0, 1.0),
        method="bounded",
        options={"xatol": float(xatol)},
    )
    candidates = [(0.0, objective(0.0)), (1.0, objective(1.0)), (float(result.x), float(result.fun))]
    selected_alpha, _ = min(candidates, key=lambda pair: (pair[1], pair[0]))
    final_estimates = fuse_aligned(aligned, selected_alpha)
    final_summary = summarize_positioning(
        final_estimates, method="late_fusion", alpha=selected_alpha
    )
    evaluation_frame = (
        pd.DataFrame(evaluations)
        .drop_duplicates(subset=["alpha"])
        .sort_values("alpha")
        .reset_index(drop=True)
    )
    return selected_alpha, final_estimates, final_summary, evaluation_frame
