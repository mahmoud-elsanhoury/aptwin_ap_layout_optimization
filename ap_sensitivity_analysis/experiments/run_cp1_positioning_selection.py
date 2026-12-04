# ============================================================
# experiments/run_cp1_positioning_selection.py
# ------------------------------------------------------------
# Purpose:
# - Select and freeze the specified RSS, RTT, and hybrid positioning settings.
#
# Scientific protocol:
# - Use measured geometry-level training/validation data only.
# - Never read official test data or AP-Twin prediction files.
# - Select by validation scenario-macro positioning RMSE.
#
# Outputs:
# - outputs/cp1/frozen_positioning_config.json
# - outputs/cp1/*validation*.csv and audit/provenance files
# ============================================================

"""Select positioning methods using measured training and validation data only."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy


WORKSPACE = Path(__file__).resolve().parents[1]
REFERENCE_REPO = WORKSPACE.parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from positioning.data_preparation import (  # noqa: E402
    SCENARIO_SCALES_M_PER_GRID_UNIT,
    prepare_measured_geometry,
)
from positioning.hybrid_fusion import select_alpha  # noqa: E402
from positioning.metrics import macro_row, summarize_positioning  # noqa: E402
from positioning.rss_knn import build_neighbour_registry, estimate_from_registry  # noqa: E402
from positioning.rtt_multilateration import (  # noqa: E402
    derive_huber_scale,
    estimate_rtt_positions,
)


CONFIG_PATH = WORKSPACE / "config" / "cp1_positioning.json"
OUTPUT_DIR = WORKSPACE / "outputs" / "cp1"


class ScientificComparisonConflict(RuntimeError):
    """Raised instead of combining accuracy and unequal failure rates."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_frame(frame: pd.DataFrame, name: str) -> Path:
    path = OUTPUT_DIR / name
    frame.to_csv(path, index=False)
    return path


def _data_audit(prepared) -> pd.DataFrame:
    rows: list[dict] = []
    for modality, split, frame in [
        ("RSS", "train", prepared.rss_train),
        ("RSS", "validation", prepared.rss_val),
        ("RTT", "train", prepared.rtt_train),
        ("RTT", "validation", prepared.rtt_val),
    ]:
        for scenario, group in frame.groupby("scenario", sort=True):
            row = {
                "modality": modality,
                "split": split,
                "scenario": scenario,
                "n_geometry_links": int(len(group)),
                "n_rps": int(group["rp_key"].nunique()),
                "n_aps": int(group["AP_id_raw"].nunique()),
            }
            if modality == "RTT":
                row["n_physically_valid_geometry_ranges"] = int(
                    group["RTT_solver_valid"].sum()
                )
                row["n_nonpositive_geometry_ranges"] = int(
                    (~group["RTT_solver_valid"]).sum()
                )
            rows.append(row)
    return pd.DataFrame(rows)


def _check_failure_comparability(best_rows: pd.DataFrame, branch: str) -> None:
    failed_counts = best_rows["n_failed"].astype(int).unique()
    if len(failed_counts) != 1:
        details = best_rows[["method", "n_failed", "failure_rate", "RMSE_m"]].to_dict(
            orient="records"
        )
        raise ScientificComparisonConflict(
            f"{branch} methods have unequal failed-estimate counts; successful-case RMSE "
            f"is not directly comparable. Details: {details}"
        )


def _check_success_population_comparability(
    estimates_by_method: dict[str, pd.DataFrame], branch: str
) -> None:
    """Require candidate RMSEs to use the same successful validation RPs."""
    populations = {
        method: set(
            map(
                tuple,
                estimates.loc[estimates["success"], ["scenario", "rp_key"]].to_numpy(),
            )
        )
        for method, estimates in estimates_by_method.items()
    }
    reference_method = sorted(populations)[0]
    reference_population = populations[reference_method]
    unequal = {
        method: len(population.symmetric_difference(reference_population))
        for method, population in populations.items()
        if population != reference_population
    }
    if unequal:
        raise ScientificComparisonConflict(
            f"{branch} candidate RMSEs use different successful-RP populations: {unequal}"
        )


def _select_rss(prepared) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    neighbour_registry = build_neighbour_registry(prepared.rss_train, prepared.rss_val)
    train_rps_per_scenario = prepared.train_rps.groupby("scenario")["rp_key"].nunique()
    maximum_global_k = int(train_rps_per_scenario.min())
    k_candidates = list(range(1, maximum_global_k + 1))

    metric_parts: list[pd.DataFrame] = []
    estimates_by_choice: dict[tuple[str, int], pd.DataFrame] = {}
    for method in ("knn", "weighted_knn"):
        for k in k_candidates:
            estimates = estimate_from_registry(
                neighbour_registry, k=k, weighted=(method == "weighted_knn")
            )
            summary = summarize_positioning(estimates, branch="RSS", method=method, k=k)
            estimates_by_choice[(method, k)] = estimates
            metric_parts.append(summary)

    all_metrics = pd.concat(metric_parts, ignore_index=True)
    macro = all_metrics.loc[all_metrics["scope"] == "scenario_macro"].copy()
    best_rows = (
        macro.sort_values(["method", "RMSE_m", "k"])
        .groupby("method", as_index=False, sort=True)
        .first()
    )
    _check_failure_comparability(best_rows, "RSS")
    _check_success_population_comparability(
        {
            str(row.method): estimates_by_choice[(str(row.method), int(row.k))]
            for row in best_rows.itertuples(index=False)
        },
        "RSS",
    )
    selected_row = best_rows.sort_values(["RMSE_m", "method", "k"]).iloc[0]
    selected_method = str(selected_row["method"])
    selected_k = int(selected_row["k"])
    selected_estimates = estimates_by_choice[(selected_method, selected_k)]
    selected_summary = summarize_positioning(
        selected_estimates,
        branch="RSS",
        method=selected_method,
        k=selected_k,
        selected=True,
    )
    selection = {
        "method": selected_method,
        "k": selected_k,
        "candidate_k_min": 1,
        "candidate_k_max": maximum_global_k,
        "validation_scenario_macro_RMSE_m": float(selected_row["RMSE_m"]),
        "validation_scenario_macro_median_error_m": float(selected_row["median_error_m"]),
        "validation_scenario_macro_P95_error_m": float(selected_row["P95_error_m"]),
        "validation_n_failed": int(selected_row["n_failed"]),
        "validation_failure_rate_macro": float(selected_row["failure_rate"]),
    }
    return selection, selected_estimates, selected_summary, all_metrics


def _select_rtt(prepared) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    huber_scale, residuals = derive_huber_scale(prepared.rtt_train)
    residual_summary = {
        "n_training_geometry_residuals": int(len(residuals)),
        "median_residual_m": float(np.median(residuals)),
        "MAD_residual_m": float(np.median(np.abs(residuals - np.median(residuals)))),
        "huber_f_scale_m": float(huber_scale),
        "minimum_residual_m": float(np.min(residuals)),
        "maximum_residual_m": float(np.max(residuals)),
    }

    estimates_by_method: dict[str, pd.DataFrame] = {}
    metric_parts: list[pd.DataFrame] = []
    for method, loss in [
        ("nonlinear_least_squares", "linear"),
        ("huber_nonlinear_least_squares", "huber"),
    ]:
        estimates = estimate_rtt_positions(
            prepared.rtt_val,
            prepared.val_rps,
            loss=loss,
            huber_scale=huber_scale if loss == "huber" else None,
        )
        estimates_by_method[method] = estimates
        metric_parts.append(
            summarize_positioning(estimates, branch="RTT", method=method)
        )

    all_metrics = pd.concat(metric_parts, ignore_index=True)
    best_rows = all_metrics.loc[all_metrics["scope"] == "scenario_macro"].copy()
    _check_failure_comparability(best_rows, "RTT")
    _check_success_population_comparability(estimates_by_method, "RTT")
    selected_row = best_rows.sort_values(["RMSE_m", "method"]).iloc[0]
    selected_method = str(selected_row["method"])
    selected_estimates = estimates_by_method[selected_method]
    selected_summary = summarize_positioning(
        selected_estimates, branch="RTT", method=selected_method, selected=True
    )
    selection = {
        "method": selected_method,
        "loss": "huber" if selected_method.startswith("huber") else "linear",
        "huber_f_scale_m": float(huber_scale),
        "validation_scenario_macro_RMSE_m": float(selected_row["RMSE_m"]),
        "validation_scenario_macro_median_error_m": float(selected_row["median_error_m"]),
        "validation_scenario_macro_P95_error_m": float(selected_row["P95_error_m"]),
        "validation_n_failed": int(selected_row["n_failed"]),
        "validation_failure_rate_macro": float(selected_row["failure_rate"]),
    }
    all_estimates = pd.concat(estimates_by_method.values(), ignore_index=True)
    return selection, selected_estimates, selected_summary, all_metrics, {
        "summary": residual_summary,
        "all_estimates": all_estimates,
    }


def _failure_counts(estimates: pd.DataFrame, branch: str) -> pd.DataFrame:
    work = estimates.copy()
    work["failure_reason"] = work["failure_reason"].replace("", "success")
    return (
        work.groupby(["method", "scenario", "failure_reason"], dropna=False)
        .size()
        .reset_index(name="count")
        .assign(branch=branch)
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    configured_scales = config["scenario_scales_m_per_grid_unit"]
    if configured_scales != SCENARIO_SCALES_M_PER_GRID_UNIT:
        raise RuntimeError("Configured coordinate scales differ from the approved implementation constants")

    print("[CP1] Preparing measured geometry data from training-side files only.")
    prepared = prepare_measured_geometry(REFERENCE_REPO)
    overlap = set(prepared.train_rps["rp_key"]).intersection(prepared.val_rps["rp_key"])
    if overlap:
        raise RuntimeError("Train/validation RP leakage detected")

    _save_frame(prepared.rss_train, "rss_geometry_train.csv")
    _save_frame(prepared.rss_val, "rss_geometry_validation.csv")
    _save_frame(prepared.rtt_train, "rtt_geometry_train.csv")
    _save_frame(prepared.rtt_val, "rtt_geometry_validation.csv")
    _save_frame(prepared.train_rps, "measured_train_rps.csv")
    _save_frame(prepared.val_rps, "measured_validation_rps.csv")
    _save_frame(_data_audit(prepared), "modality_geometry_audit.csv")

    print("[CP1] Selecting RSS method and one global k on measured validation data.")
    rss_selection, rss_estimates, rss_summary, rss_candidates = _select_rss(prepared)
    _save_frame(rss_candidates, "rss_candidate_validation_metrics.csv")
    _save_frame(rss_estimates, "rss_selected_validation_estimates.csv")
    _save_frame(rss_summary, "rss_selected_validation_metrics.csv")

    print("[CP1] Selecting RTT loss on measured validation data.")
    rtt_selection, rtt_estimates, rtt_summary, rtt_metrics, rtt_extra = _select_rtt(prepared)
    _save_frame(rtt_metrics, "rtt_candidate_validation_metrics.csv")
    _save_frame(rtt_extra["all_estimates"], "rtt_candidate_validation_estimates.csv")
    _save_frame(rtt_estimates, "rtt_selected_validation_estimates.csv")
    _save_frame(rtt_summary, "rtt_selected_validation_metrics.csv")
    (OUTPUT_DIR / "rtt_training_residual_summary.json").write_text(
        json.dumps(rtt_extra["summary"], indent=2), encoding="utf-8"
    )

    print("[CP1] Calibrating the single late-fusion alpha on measured validation data.")
    alpha, hybrid_estimates, hybrid_summary, alpha_evaluations = select_alpha(
        rss_estimates,
        rtt_estimates,
        xatol=float(config["hybrid"]["optimizer_xatol"]),
    )
    _save_frame(alpha_evaluations, "hybrid_alpha_validation_search.csv")
    _save_frame(hybrid_estimates, "hybrid_selected_validation_estimates.csv")
    _save_frame(hybrid_summary, "hybrid_selected_validation_metrics.csv")

    hybrid_macro = macro_row(hybrid_summary)
    hybrid_rmse = float(hybrid_macro["RMSE_m"])
    hybrid_selection = {
        "alpha_RSS": float(alpha),
        "alpha_RTT": float(1.0 - alpha),
        "validation_scenario_macro_RMSE_m": hybrid_rmse,
        "validation_scenario_macro_median_error_m": float(hybrid_macro["median_error_m"]),
        "validation_scenario_macro_P95_error_m": float(hybrid_macro["P95_error_m"]),
        "validation_n_failed": int(hybrid_macro["n_failed"]),
        "validation_failure_rate_macro": float(hybrid_macro["failure_rate"]),
        "comparison_to_selected_RTT": {
            "hybrid_RMSE_m_on_127_successful_RPs": hybrid_rmse,
            "RTT_RMSE_m_on_126_successful_RPs": float(
                rtt_selection["validation_scenario_macro_RMSE_m"]
            ),
            "hybrid_failed": int(hybrid_macro["n_failed"]),
            "RTT_failed": int(rtt_selection["validation_n_failed"]),
            "interpretation": "not directly rankable by RMSE because success populations differ"
        },
        "primary_downstream_decision": "approval_required_due_accuracy_failure_conflict",
        "fallback_counts": {
            str(key): int(value)
            for key, value in hybrid_estimates["fallback"].value_counts().sort_index().items()
        },
    }

    all_selected_metrics = pd.concat(
        [rss_summary, rtt_summary, hybrid_summary.assign(branch="HYBRID")],
        ignore_index=True,
    )
    _save_frame(all_selected_metrics, "selected_validation_metrics_all_branches.csv")
    all_failures = pd.concat(
        [
            _failure_counts(rss_estimates, "RSS"),
            _failure_counts(rtt_extra["all_estimates"], "RTT"),
        ],
        ignore_index=True,
    )
    _save_frame(all_failures, "failure_counts.csv")
    _save_frame(
        hybrid_estimates.groupby(["scenario", "fallback"]).size().reset_index(name="count"),
        "hybrid_fallback_counts.csv",
    )

    frozen = {
        "checkpoint": 1,
        "status": "frozen_from_measured_validation",
        "analysis_level": "geometry",
        "coordinate_scales_m_per_grid_unit": SCENARIO_SCALES_M_PER_GRID_UNIT,
        "rss": {
            **rss_selection,
            "fingerprint_distance": "RMSE over common APs only",
            "missing_RSS_imputation": False,
        },
        "rtt": {
            **rtt_selection,
            "range_validity": "finite geometry-level RTT mean strictly greater than zero metres",
            "initial_position": "valid-AP centroid",
            "solver_method": "scipy.optimize.least_squares(method='trf', unbounded)",
            "feasibility": "valid AP coordinates affinely span 2-D; solver success; finite solution/cost; full-column-rank final Jacobian",
        },
        "hybrid": hybrid_selection,
        "selection_metric": "measured-validation scenario-macro positioning RMSE",
        "official_test_data_accessed": False,
        "ap_twin_predictions_accessed": False,
    }
    frozen_path = OUTPUT_DIR / "frozen_positioning_config.json"
    frozen_path.write_text(json.dumps(frozen, indent=2), encoding="utf-8")

    manifest = {
        "checkpoint": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": "python experiments/run_cp1_positioning_selection.py",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "experiment_config": str(CONFIG_PATH.relative_to(WORKSPACE)),
        "experiment_config_sha256": _sha256(CONFIG_PATH),
        "inputs": [
            {
                "path": str(path.relative_to(REFERENCE_REPO)),
                "sha256": _sha256(path),
            }
            for path in prepared.input_paths
        ],
        "implementation_files": [
            {
                "path": str(path.relative_to(WORKSPACE)),
                "sha256": _sha256(path),
            }
            for path in [
                WORKSPACE / "positioning" / "data_preparation.py",
                WORKSPACE / "positioning" / "rss_knn.py",
                WORKSPACE / "positioning" / "rtt_multilateration.py",
                WORKSPACE / "positioning" / "hybrid_fusion.py",
                WORKSPACE / "positioning" / "metrics.py",
                WORKSPACE / "experiments" / "run_cp1_positioning_selection.py",
                WORKSPACE / "tests" / "test_cp1_positioning.py",
            ]
        ],
        "official_test_data_accessed": False,
        "ap_twin_predictions_accessed": False,
    }
    (OUTPUT_DIR / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(f"[CP1] Frozen RSS: {rss_selection['method']} k={rss_selection['k']}")
    print(f"[CP1] Frozen RTT: {rtt_selection['method']}")
    print(f"[CP1] Frozen hybrid alpha_RSS={alpha:.10f}, alpha_RTT={1.0-alpha:.10f}")
    print(f"[CP1] Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
