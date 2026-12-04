# ============================================================
# planning/relocation_robustness.py
# ------------------------------------------------------------
# Purpose:
# - Preserve paired empirical residual evidence for CP8 robustness.
# - Propagate one perturbed AP through the exact frozen KNN/RTT/hybrid rules.
#
# Scientific protocol:
# - Residuals are measured minus predicted and sampled with replacement.
# - Only the relocated AP changes; unchanged AP measurements remain fixed.
# - Fast batch calculations reproduce the frozen estimators without changing
#   their distance, validity, feasibility, fusion, or failure rules.
# ============================================================

"""Scientific and computational helpers for CP8 relocation robustness."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any

import numpy as np
import pandas as pd

from positioning.rtt_multilateration import solve_multilateration


RSS_SENTINEL_DBM = -200.0
RTT_SENTINEL_M = 100.0


def required_bernoulli_repetitions(
    *,
    two_sided_normal_quantile: float,
    maximum_worst_case_half_width: float,
) -> int:
    """Return the fixed worst-case Bernoulli Monte Carlo sample size."""
    z = float(two_sided_normal_quantile)
    half_width = float(maximum_worst_case_half_width)
    if z <= 0.0 or not 0.0 < half_width < 1.0:
        raise ValueError("The precision specification must be positive")
    required = z**2 * 0.25 / half_width**2
    return int(ceil(required - 1e-12))


def cell_rngs(
    *,
    base_entropy: int,
    scenario_index: int,
    model_seed_index: int,
) -> tuple[np.random.Generator, np.random.Generator]:
    """Create execution-order-independent reference and query RNG streams."""
    prefix = (int(scenario_index), int(model_seed_index))
    reference = np.random.Generator(
        np.random.PCG64DXSM(
            np.random.SeedSequence(
                int(base_entropy),
                spawn_key=(*prefix, 0),
            )
        )
    )
    query = np.random.Generator(
        np.random.PCG64DXSM(
            np.random.SeedSequence(
                int(base_entropy),
                spawn_key=(*prefix, 1),
            )
        )
    )
    return reference, query


def paired_query_residual_pool(
    archived: pd.DataFrame,
    *,
    scenario: str,
    ap_id: int,
    seed: int,
) -> pd.DataFrame:
    """Return one measured-minus-predicted RSS/RTT residual pair per AP-RP."""
    selected = archived.loc[
        (archived["heldout_scenario"].astype(str) == str(scenario))
        & (archived["heldout_AP_id"].astype(int) == int(ap_id))
        & (archived["seed"].astype(int) == int(seed))
    ].copy()
    if selected.empty:
        raise RuntimeError(f"No query residual evidence for {scenario}/AP{ap_id}/seed{seed}")
    if not selected["prediction_finite"].astype(bool).all():
        raise RuntimeError("Selected query residual evidence contains nonfinite prediction")
    if selected.duplicated(["rp_key", "modality"]).any():
        raise RuntimeError("Duplicate query residual identity")
    modalities = set(selected["modality"].astype(str))
    if modalities != {"RSS", "RTT"}:
        raise RuntimeError("The approved selected-AP query residual evidence is not paired")
    selected["residual_measured_minus_predicted"] = -selected[
        "residual_pred_minus_measured"
    ].astype(float)
    pivot = selected.pivot(
        index="rp_key",
        columns="modality",
        values="residual_measured_minus_predicted",
    )
    if pivot[["RSS", "RTT"]].isna().any().any():
        raise RuntimeError("RSS/RTT query residual identities do not form complete pairs")
    pivot = pivot.rename(
        columns={
            "RSS": "RSS_residual_measured_minus_predicted_dB",
            "RTT": "RTT_residual_measured_minus_predicted_m",
        }
    ).reset_index()
    pivot.insert(0, "seed", int(seed))
    pivot.insert(0, "selected_AP_id", int(ap_id))
    pivot.insert(0, "scenario", str(scenario))
    return pivot.sort_values("rp_key", kind="stable").reset_index(drop=True)


def reference_rss_residual_pool(
    archived_predictions: pd.DataFrame,
    measured_reference_rss: pd.DataFrame,
    *,
    scenario: str,
    ap_id: int,
    seed: int,
) -> pd.DataFrame:
    """Construct reference-side measured-minus-predicted RSS residuals once."""
    predicted = archived_predictions.loc[
        (archived_predictions["scenario"].astype(str) == str(scenario))
        & (archived_predictions["heldout_AP_id"].astype(int) == int(ap_id))
        & (archived_predictions["seed"].astype(int) == int(seed))
        & (archived_predictions["split"].astype(str) == "train_reference")
        & (archived_predictions["modality"].astype(str) == "RSS")
    ][["scenario", "rp_key", "AP_id_raw", "predicted_value", "prediction_finite"]].copy()
    measured = measured_reference_rss.loc[
        (measured_reference_rss["scenario"].astype(str) == str(scenario))
        & (measured_reference_rss["AP_id_raw"].astype(int) == int(ap_id))
    ][["scenario", "rp_key", "AP_id_raw", "RSS_dBm"]].copy()
    if predicted.empty or measured.empty:
        raise RuntimeError("Reference residual evidence is empty")
    merged = predicted.merge(
        measured,
        on=["scenario", "rp_key", "AP_id_raw"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not (merged["_merge"] == "both").all():
        raise RuntimeError("Reference prediction and measured link domains differ")
    if not merged["prediction_finite"].astype(bool).all():
        raise RuntimeError("Reference residual evidence contains nonfinite prediction")
    output = merged[["rp_key", "RSS_dBm", "predicted_value"]].copy()
    output["RSS_residual_measured_minus_predicted_dB"] = (
        output["RSS_dBm"].astype(float) - output["predicted_value"].astype(float)
    )
    output = output.rename(
        columns={
            "RSS_dBm": "measured_RSS_dBm",
            "predicted_value": "original_coordinate_predicted_RSS_dBm",
        }
    )
    output.insert(0, "seed", int(seed))
    output.insert(0, "selected_AP_id", int(ap_id))
    output.insert(0, "scenario", str(scenario))
    return output.sort_values("rp_key", kind="stable").reset_index(drop=True)


@dataclass(frozen=True)
class FastRSSState:
    """Fixed common-AP RSS terms with one resampled AP left variable."""

    query_rp_keys: tuple[str, ...]
    truth_positions_m: np.ndarray
    reference_rp_keys: tuple[str, ...]
    reference_positions_m: np.ndarray
    fixed_squared_difference: np.ndarray
    fixed_common_count: np.ndarray
    reference_link_slot: np.ndarray
    query_link_slot: np.ndarray
    reference_base_prediction: np.ndarray
    query_base_prediction: np.ndarray
    k: int


def _rss_fingerprints(frame: pd.DataFrame) -> dict[str, dict[int, float]]:
    output: dict[str, dict[int, float]] = {}
    for rp_key, group in frame.groupby("rp_key", sort=True):
        if group["AP_id_raw"].astype(int).duplicated().any():
            raise RuntimeError(f"Duplicate RSS AP in fingerprint: {rp_key}")
        output[str(rp_key)] = dict(
            zip(
                group["AP_id_raw"].astype(int),
                group["RSS_dBm"].astype(float),
                strict=True,
            )
        )
    return output


def build_fast_rss_state(
    measured_reference_rss: pd.DataFrame,
    measured_query_rss: pd.DataFrame,
    frozen_rps: pd.DataFrame,
    relocated_reference_predictions: pd.DataFrame,
    relocated_query_predictions: pd.DataFrame,
    *,
    ap_id: int,
    k: int,
) -> FastRSSState:
    """Precompute the unchanged common-AP contribution to frozen RSS KNN."""
    unchanged_reference = measured_reference_rss.loc[
        measured_reference_rss["AP_id_raw"].astype(int) != int(ap_id)
    ].copy()
    unchanged_query = measured_query_rss.loc[
        measured_query_rss["AP_id_raw"].astype(int) != int(ap_id)
    ].copy()
    query_rps = frozen_rps.sort_values("rp_key", kind="stable").reset_index(drop=True)
    query_keys = tuple(query_rps["rp_key"].astype(str))

    reference_positions = measured_reference_rss[
        ["rp_key", "RP_x_m", "RP_y_m"]
    ].drop_duplicates().sort_values("rp_key", kind="stable").reset_index(drop=True)
    reference_keys = tuple(reference_positions["rp_key"].astype(str))
    reference_key_to_index = {key: index for index, key in enumerate(reference_keys)}
    query_key_to_index = {key: index for index, key in enumerate(query_keys)}

    reference_fixed = _rss_fingerprints(unchanged_reference)
    query_fixed = _rss_fingerprints(unchanged_query)
    squared = np.zeros((len(query_keys), len(reference_keys)), dtype=float)
    counts = np.zeros_like(squared, dtype=np.int16)
    for query_index, query_key in enumerate(query_keys):
        query_values = query_fixed.get(query_key, {})
        for reference_index, reference_key in enumerate(reference_keys):
            reference_values = reference_fixed.get(reference_key, {})
            common = sorted(set(query_values).intersection(reference_values))
            if common:
                differences = np.asarray(
                    [reference_values[ap] - query_values[ap] for ap in common],
                    dtype=float,
                )
                squared[query_index, reference_index] = float(np.sum(differences**2))
                counts[query_index, reference_index] = int(len(common))

    ref_predictions = relocated_reference_predictions.sort_values(
        "rp_key", kind="stable"
    ).reset_index(drop=True)
    query_predictions = relocated_query_predictions.sort_values(
        "rp_key", kind="stable"
    ).reset_index(drop=True)
    if ref_predictions["rp_key"].astype(str).duplicated().any():
        raise RuntimeError("Duplicate relocated reference RSS prediction")
    if query_predictions["rp_key"].astype(str).duplicated().any():
        raise RuntimeError("Duplicate relocated query RSS prediction")

    reference_slot = np.full(len(reference_keys), -1, dtype=int)
    for slot, rp_key in enumerate(ref_predictions["rp_key"].astype(str)):
        if rp_key not in reference_key_to_index:
            raise RuntimeError("Relocated reference prediction creates an RP")
        reference_slot[reference_key_to_index[rp_key]] = slot
    query_slot = np.full(len(query_keys), -1, dtype=int)
    for slot, rp_key in enumerate(query_predictions["rp_key"].astype(str)):
        if rp_key in query_key_to_index:
            query_slot[query_key_to_index[rp_key]] = slot

    return FastRSSState(
        query_rp_keys=query_keys,
        truth_positions_m=query_rps[["RP_x_m", "RP_y_m"]].to_numpy(dtype=float),
        reference_rp_keys=reference_keys,
        reference_positions_m=reference_positions[["RP_x_m", "RP_y_m"]].to_numpy(
            dtype=float
        ),
        fixed_squared_difference=squared,
        fixed_common_count=counts,
        reference_link_slot=reference_slot,
        query_link_slot=query_slot,
        reference_base_prediction=ref_predictions["predicted_value"].to_numpy(dtype=float),
        query_base_prediction=query_predictions["predicted_value"].to_numpy(dtype=float),
        k=int(k),
    )


def estimate_rss_batch(
    state: FastRSSState,
    reference_residual_draws: np.ndarray,
    query_rss_residual_draws: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate frozen common-AP unweighted KNN for a batch of repetitions."""
    reference_draws = np.asarray(reference_residual_draws, dtype=float)
    query_draws = np.asarray(query_rss_residual_draws, dtype=float)
    if reference_draws.ndim != 2 or query_draws.ndim != 2:
        raise ValueError("Residual draws must be two-dimensional")
    if len(reference_draws) != len(query_draws):
        raise ValueError("Reference and query draw batches must have equal length")
    if reference_draws.shape[1] != len(state.reference_base_prediction):
        raise ValueError("Reference draw link count differs from the frozen domain")
    if query_draws.shape[1] != len(state.query_base_prediction):
        raise ValueError("Query draw link count differs from the frozen domain")

    batch = len(reference_draws)
    n_reference = len(state.reference_rp_keys)
    n_query = len(state.query_rp_keys)
    reference_values = np.full((batch, n_reference), np.nan, dtype=float)
    query_values = np.full((batch, n_query), np.nan, dtype=float)
    reference_present = state.reference_link_slot >= 0
    query_present = state.query_link_slot >= 0
    ref_slots = state.reference_link_slot[reference_present]
    query_slots = state.query_link_slot[query_present]
    reference_values[:, reference_present] = (
        state.reference_base_prediction[ref_slots][None, :]
        + reference_draws[:, ref_slots]
    )
    query_values[:, query_present] = (
        state.query_base_prediction[query_slots][None, :]
        + query_draws[:, query_slots]
    )
    reference_valid = np.isfinite(reference_values) & (
        reference_values > RSS_SENTINEL_DBM
    )
    query_valid = np.isfinite(query_values) & (query_values > RSS_SENTINEL_DBM)

    both = query_valid[:, :, None] & reference_valid[:, None, :]
    selected_difference = (
        reference_values[:, None, :] - query_values[:, :, None]
    )
    total_squared = state.fixed_squared_difference[None, :, :] + np.where(
        both,
        selected_difference**2,
        0.0,
    )
    total_count = state.fixed_common_count[None, :, :] + both.astype(np.int16)
    score = np.full((batch, n_query, n_reference), np.inf, dtype=float)
    np.divide(total_squared, total_count, out=score, where=total_count > 0)

    order = np.argsort(score, axis=2, kind="stable")[:, :, : state.k]
    selected_scores = np.take_along_axis(score, order, axis=2)
    finite = np.isfinite(selected_scores)
    positions = state.reference_positions_m[order]
    counts = finite.sum(axis=2)
    estimates = np.full((batch, n_query, 2), np.nan, dtype=float)
    summed = np.where(finite[:, :, :, None], positions, 0.0).sum(axis=2)
    np.divide(
        summed,
        counts[:, :, None],
        out=estimates,
        where=counts[:, :, None] > 0,
    )
    return estimates, counts > 0


@dataclass(frozen=True)
class RTTLookup:
    """Exact frozen RTT solver results for every empirical paired residual."""

    estimates_m: np.ndarray
    success: np.ndarray
    failure_reason: np.ndarray
    query_link_slot: np.ndarray


def build_rtt_lookup(
    measured_query_rtt: pd.DataFrame,
    frozen_rps: pd.DataFrame,
    relocated_query_predictions: pd.DataFrame,
    query_rtt_residual_pool: np.ndarray,
    *,
    ap_id: int,
    loss: str,
) -> RTTLookup:
    """Solve every distinct selected-AP RTT perturbation with the frozen solver."""
    query_rps = frozen_rps.sort_values("rp_key", kind="stable").reset_index(drop=True)
    query_keys = tuple(query_rps["rp_key"].astype(str))
    query_key_to_index = {key: index for index, key in enumerate(query_keys)}
    predictions = relocated_query_predictions.sort_values(
        "rp_key", kind="stable"
    ).reset_index(drop=True)
    if predictions["rp_key"].astype(str).duplicated().any():
        raise RuntimeError("Duplicate relocated query RTT prediction")
    query_slot = np.full(len(query_keys), -1, dtype=int)
    for slot, rp_key in enumerate(predictions["rp_key"].astype(str)):
        if rp_key in query_key_to_index:
            query_slot[query_key_to_index[rp_key]] = slot

    pool = np.asarray(query_rtt_residual_pool, dtype=float)
    if pool.ndim != 1 or not len(pool) or not np.isfinite(pool).all():
        raise ValueError("Query RTT residual pool must be a finite nonempty vector")
    estimates = np.full((len(query_keys), len(pool), 2), np.nan, dtype=float)
    success = np.zeros((len(query_keys), len(pool)), dtype=bool)
    reasons = np.empty((len(query_keys), len(pool)), dtype=object)
    unchanged = measured_query_rtt.loc[
        measured_query_rtt["AP_id_raw"].astype(int) != int(ap_id)
    ].copy()

    for query_index, rp_key in enumerate(query_keys):
        fixed = unchanged.loc[unchanged["rp_key"].astype(str) == rp_key].sort_values(
            "AP_id_raw", kind="stable"
        )
        fixed_positions = fixed[["AP_x_m", "AP_y_m"]].to_numpy(dtype=float)
        fixed_ranges = fixed["RTT_m"].to_numpy(dtype=float)
        slot = int(query_slot[query_index])
        values = (
            predictions.loc[slot, "predicted_value"] + pool
            if slot >= 0
            else np.full(len(pool), np.nan)
        )
        for pool_index, value in enumerate(values):
            ap_positions = fixed_positions
            ranges = fixed_ranges
            if slot >= 0 and np.isfinite(value) and float(value) < RTT_SENTINEL_M:
                candidate = predictions.iloc[slot]
                ap_positions = np.vstack(
                    [
                        fixed_positions,
                        [float(candidate.AP_x_m), float(candidate.AP_y_m)],
                    ]
                )
                ranges = np.concatenate([fixed_ranges, [float(value)]])
                ap_ids = np.concatenate(
                    [fixed["AP_id_raw"].to_numpy(dtype=int), [int(ap_id)]]
                )
                order = np.argsort(ap_ids, kind="stable")
                ap_positions = ap_positions[order]
                ranges = ranges[order]
            solved = solve_multilateration(ap_positions, ranges, loss=str(loss))
            estimates[query_index, pool_index] = solved.estimate_m
            success[query_index, pool_index] = solved.success
            reasons[query_index, pool_index] = solved.failure_reason
    return RTTLookup(estimates, success, reasons, query_slot)


def rtt_estimates_from_draws(
    lookup: RTTLookup,
    query_pool_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map each target query link's paired draw to its exact RTT solution."""
    indices = np.asarray(query_pool_indices, dtype=int)
    if indices.ndim != 2:
        raise ValueError("Query pool indices must be two-dimensional")
    batch = len(indices)
    n_query = len(lookup.query_link_slot)
    estimates = np.full((batch, n_query, 2), np.nan, dtype=float)
    success = np.zeros((batch, n_query), dtype=bool)
    reasons = np.empty((batch, n_query), dtype=object)
    for query_index, slot in enumerate(lookup.query_link_slot):
        if slot >= 0:
            selected = indices[:, int(slot)]
        else:
            selected = np.zeros(batch, dtype=int)
        estimates[:, query_index] = lookup.estimates_m[query_index, selected]
        success[:, query_index] = lookup.success[query_index, selected]
        reasons[:, query_index] = lookup.failure_reason[query_index, selected]
    return estimates, success, reasons


def fuse_hybrid_batch(
    rss_estimates: np.ndarray,
    rss_success: np.ndarray,
    rtt_estimates: np.ndarray,
    rtt_success: np.ndarray,
    *,
    alpha_rss: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the frozen late-fusion and single-modality fallback rules."""
    alpha = float(alpha_rss)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("Hybrid alpha must lie in [0, 1]")
    estimates = np.full_like(rss_estimates, np.nan, dtype=float)
    both = rss_success & rtt_success
    rss_only = rss_success & ~rtt_success
    rtt_only = rtt_success & ~rss_success
    estimates[both] = (
        alpha * rss_estimates[both] + (1.0 - alpha) * rtt_estimates[both]
    )
    estimates[rss_only] = rss_estimates[rss_only]
    estimates[rtt_only] = rtt_estimates[rtt_only]
    return estimates, rss_success | rtt_success


def summarize_seed_repetitions(
    repetitions: pd.DataFrame,
    *,
    confidence_quantile: float,
) -> dict[str, Any]:
    """Summarize one fixed scenario/model-seed Monte Carlo cell."""
    total = int(len(repetitions))
    if total == 0:
        raise ValueError("Cannot summarize an empty robustness cell")
    complete = repetitions["complete_population_success"].astype(bool)
    primary = repetitions["complete_success_and_improved"].astype(bool)
    fraction = float(primary.mean())
    mcse = float(np.sqrt(fraction * (1.0 - fraction) / total))
    deltas = repetitions.loc[complete, "delta_RMSE_m"].to_numpy(dtype=float)
    output: dict[str, Any] = {
        "n_fixed_repetitions": total,
        "n_complete_population_success": int(complete.sum()),
        "n_positioning_failure_repetitions": int((~complete).sum()),
        "complete_population_success_frequency": float(complete.mean()),
        "positioning_failure_frequency": float((~complete).mean()),
        "n_complete_success_and_improved": int(primary.sum()),
        "primary_robustness_frequency": fraction,
        "primary_frequency_Monte_Carlo_SE": mcse,
        "primary_frequency_95pct_Monte_Carlo_half_width": float(
            confidence_quantile * mcse
        ),
        "n_defined_delta_RMSE": int(len(deltas)),
        "delta_RMSE_m_mean": float(np.mean(deltas)) if len(deltas) else np.nan,
        "delta_RMSE_m_sample_std": (
            float(np.std(deltas, ddof=1)) if len(deltas) > 1 else np.nan
        ),
        "delta_RMSE_m_median": float(np.median(deltas)) if len(deltas) else np.nan,
        "delta_RMSE_m_P2_5": (
            float(np.percentile(deltas, 2.5)) if len(deltas) else np.nan
        ),
        "delta_RMSE_m_P97_5": (
            float(np.percentile(deltas, 97.5)) if len(deltas) else np.nan
        ),
    }
    return output
