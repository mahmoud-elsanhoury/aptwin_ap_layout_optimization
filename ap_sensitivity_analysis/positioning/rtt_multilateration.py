# ============================================================
# positioning/rtt_multilateration.py
# ------------------------------------------------------------
# Purpose:
# - Implement the two specified RTT multilateration candidates.
#
# Scientific protocol:
# - Use SciPy's trusted nonlinear least-squares solver in physical metres.
# - Exclude nonpositive ranges and record infeasible geometry as failure.
# ============================================================

"""Linear-loss and Huber-loss nonlinear RTT multilateration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


@dataclass(frozen=True)
class SolverResult:
    estimate_m: np.ndarray
    success: bool
    failure_reason: str
    n_valid_ranges: int
    jacobian_rank: int
    cost: float
    nfev: int


def physically_valid_rtt_mask(values) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return np.isfinite(values) & (values > 0.0)


def derive_huber_scale(training_rtt: pd.DataFrame) -> tuple[float, pd.Series]:
    """Derive a global robust scale from training-side physical residuals."""
    valid = training_rtt.loc[physically_valid_rtt_mask(training_rtt["RTT_m"])].copy()
    geometric_distance = np.sqrt(
        (valid["RP_x_m"] - valid["AP_x_m"]) ** 2
        + (valid["RP_y_m"] - valid["AP_y_m"]) ** 2
    )
    residuals = valid["RTT_m"] - geometric_distance
    centre = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - centre)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale <= 0.0:
        raise RuntimeError("Training-side RTT residual MAD does not yield a positive Huber scale")
    return float(scale), residuals


def solve_multilateration(
    ap_positions_m,
    ranges_m,
    *,
    loss: str,
    huber_scale: float | None = None,
) -> SolverResult:
    """Solve in 2-D and use solver/Jacobian evidence for feasibility."""
    ap_positions = np.asarray(ap_positions_m, dtype=float)
    ranges = np.asarray(ranges_m, dtype=float)
    if ap_positions.ndim != 2 or ap_positions.shape[1] != 2:
        raise ValueError("AP positions must have shape (n, 2)")
    if len(ap_positions) != len(ranges):
        raise ValueError("AP positions and ranges must have equal length")

    valid = physically_valid_rtt_mask(ranges) & np.isfinite(ap_positions).all(axis=1)
    ap_positions = ap_positions[valid]
    ranges = ranges[valid]
    if len(ranges) == 0:
        return SolverResult(
            np.array([np.nan, np.nan]), False, "no_physically_valid_ranges", 0, 0, np.nan, 0
        )

    # Identifiability is decided from anchor geometry, not an arbitrary AP-count
    # threshold.  In 2-D, anchors that do not affinely span both dimensions admit
    # mirror/continuum ambiguities even when a local solver Jacobian is full rank.
    anchor_geometry_rank = int(
        np.linalg.matrix_rank(ap_positions - ap_positions.mean(axis=0, keepdims=True))
    )
    if anchor_geometry_rank != 2:
        return SolverResult(
            np.array([np.nan, np.nan]),
            False,
            "nonidentifiable_ap_geometry",
            len(ranges),
            0,
            np.nan,
            0,
        )

    if loss not in {"linear", "huber"}:
        raise ValueError(f"Unsupported loss: {loss}")
    if loss == "huber" and (huber_scale is None or huber_scale <= 0.0):
        raise ValueError("Huber loss requires a positive training-derived scale")

    initial = ap_positions.mean(axis=0)

    def residual(position):
        return np.linalg.norm(position - ap_positions, axis=1) - ranges

    try:
        result = least_squares(
            residual,
            x0=initial,
            method="trf",
            loss=loss,
            f_scale=1.0 if loss == "linear" else float(huber_scale),
        )
    except Exception as exc:  # solver failures must be retained as outcomes
        return SolverResult(
            np.array([np.nan, np.nan]),
            False,
            f"solver_exception:{type(exc).__name__}",
            len(ranges),
            0,
            np.nan,
            0,
        )

    jacobian_rank = int(np.linalg.matrix_rank(np.asarray(result.jac, dtype=float)))
    finite = bool(np.isfinite(result.x).all() and np.isfinite(result.cost))
    success = bool(result.success and finite and jacobian_rank == 2)
    if not result.success:
        reason = "solver_not_converged"
    elif not finite:
        reason = "nonfinite_solution"
    elif jacobian_rank != 2:
        reason = "rank_deficient_solution"
    else:
        reason = ""
    estimate = np.asarray(result.x, dtype=float) if success else np.array([np.nan, np.nan])
    return SolverResult(
        estimate,
        success,
        reason,
        len(ranges),
        jacobian_rank,
        float(result.cost),
        int(result.nfev),
    )


def estimate_rtt_positions(
    validation_rtt: pd.DataFrame,
    validation_rps: pd.DataFrame,
    *,
    loss: str,
    huber_scale: float | None = None,
) -> pd.DataFrame:
    grouped = {
        (str(scenario), str(rp_key)): group
        for (scenario, rp_key), group in validation_rtt.groupby(["scenario", "rp_key"], sort=True)
    }
    rows: list[dict] = []
    method = "nonlinear_least_squares" if loss == "linear" else "huber_nonlinear_least_squares"
    for rp in validation_rps.itertuples(index=False):
        key = (str(rp.scenario), str(rp.rp_key))
        group = grouped.get(key)
        if group is None:
            ap_positions = np.empty((0, 2), dtype=float)
            ranges = np.empty(0, dtype=float)
            n_available = 0
        else:
            ap_positions = group[["AP_x_m", "AP_y_m"]].to_numpy(dtype=float)
            ranges = group["RTT_m"].to_numpy(dtype=float)
            n_available = len(group)
        solved = solve_multilateration(
            ap_positions,
            ranges,
            loss=loss,
            huber_scale=huber_scale,
        )
        rows.append(
            {
                "scenario": str(rp.scenario),
                "rp_key": str(rp.rp_key),
                "true_x_m": float(rp.RP_x_m),
                "true_y_m": float(rp.RP_y_m),
                "estimate_x_m": float(solved.estimate_m[0]),
                "estimate_y_m": float(solved.estimate_m[1]),
                "success": solved.success,
                "failure_reason": solved.failure_reason,
                "method": method,
                "n_available_links": int(n_available),
                "n_physically_valid_ranges": int(solved.n_valid_ranges),
                "jacobian_rank": int(solved.jacobian_rank),
                "solver_cost": float(solved.cost),
                "solver_nfev": int(solved.nfev),
                "huber_scale_m": float(huber_scale) if loss == "huber" else np.nan,
            }
        )
    return pd.DataFrame(rows)
