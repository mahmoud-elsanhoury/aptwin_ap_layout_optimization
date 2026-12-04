# ============================================================
# experiments/run_cp2_positioning_fidelity.py
# ------------------------------------------------------------
# Purpose:
# - Evaluate measured-versus-AP-Twin positioning fidelity on official test RPs.
#
# Scientific protocol:
# - Load the frozen CP1 settings without retuning.
# - Run identical RSS, RTT, and hybrid positioning code for both sources.
# - Keep measured and twin validity/failures independent.
# - Treat twin predictions as conditional on saved existing links.
#
# Outputs:
# - outputs/cp2/positioning_metrics_by_source.csv
# - outputs/cp2/paired_position_fidelity_metrics.csv
# - outputs/cp2/failure_comparison.csv and reproducibility artifacts
# ============================================================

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

from positioning.cp2_data import prepare_cp2_test_data  # noqa: E402
from positioning.hybrid_fusion import align_estimates, fuse_aligned  # noqa: E402
from positioning.metrics import add_positioning_error, summarize_positioning  # noqa: E402
from positioning.rss_knn import build_neighbour_registry, estimate_from_registry  # noqa: E402
from positioning.rtt_multilateration import estimate_rtt_positions  # noqa: E402


CP2_CONFIG_PATH = WORKSPACE / "config" / "cp2_positioning_fidelity.json"
CP1_CONFIG_PATH = WORKSPACE / "outputs" / "cp1" / "frozen_positioning_config.json"
RSS_REFERENCE_PATH = WORKSPACE / "outputs" / "cp1" / "rss_geometry_train.csv"
OUTPUT_DIR = WORKSPACE / "outputs" / "cp2"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_and_verify_frozen_configuration() -> tuple[dict, dict]:
    cp2 = json.loads(CP2_CONFIG_PATH.read_text(encoding="utf-8"))
    actual_hash = _sha256(CP1_CONFIG_PATH)
    if actual_hash != cp2["frozen_cp1_config_sha256"]:
        raise RuntimeError(
            f"Frozen CP1 configuration hash changed: {actual_hash}; "
            f"expected {cp2['frozen_cp1_config_sha256']}"
        )
    cp1 = json.loads(CP1_CONFIG_PATH.read_text(encoding="utf-8"))
    if cp1["rss"]["method"] != "knn" or int(cp1["rss"]["k"]) != 21:
        raise RuntimeError("Frozen RSS method differs from approved CP1")
    if cp1["rtt"]["method"] != "nonlinear_least_squares" or cp1["rtt"]["loss"] != "linear":
        raise RuntimeError("Frozen RTT method differs from approved CP1")
    if not np.isclose(cp1["hybrid"]["alpha_RSS"], 0.033663064739976226, rtol=0.0, atol=1e-15):
        raise RuntimeError("Frozen hybrid alpha differs from approved CP1")
    return cp1, cp2


def _complete_rss_population(estimates: pd.DataFrame, test_rps: pd.DataFrame) -> pd.DataFrame:
    """Record a failure if an RP has no valid RSS query fingerprint at all."""
    population = test_rps[["scenario", "rp_key", "RP_x_m", "RP_y_m"]].rename(
        columns={"RP_x_m": "population_true_x_m", "RP_y_m": "population_true_y_m"}
    )
    merged = population.merge(
        estimates,
        on=["scenario", "rp_key"],
        how="left",
        validate="one_to_one",
    )
    missing = merged["success"].isna()
    merged.loc[missing, "true_x_m"] = merged.loc[missing, "population_true_x_m"]
    merged.loc[missing, "true_y_m"] = merged.loc[missing, "population_true_y_m"]
    merged.loc[missing, "estimate_x_m"] = np.nan
    merged.loc[missing, "estimate_y_m"] = np.nan
    merged.loc[missing, "success"] = False
    merged.loc[missing, "failure_reason"] = "no_valid_query_fingerprint"
    merged.loc[missing, "method"] = "knn"
    merged.loc[missing, "k"] = 21
    merged["success"] = merged["success"].astype(bool)
    return merged.drop(columns=["population_true_x_m", "population_true_y_m"])


def run_frozen_positioning(
    *,
    source: str,
    rss_queries: pd.DataFrame,
    rtt_queries: pd.DataFrame,
    test_rps: pd.DataFrame,
    rss_reference: pd.DataFrame,
    frozen: dict,
) -> dict[str, pd.DataFrame]:
    """Use the same frozen code path for measured and twin inputs."""
    registry = build_neighbour_registry(rss_reference, rss_queries)
    rss = estimate_from_registry(registry, k=int(frozen["rss"]["k"]), weighted=False)
    rss = _complete_rss_population(rss, test_rps)
    rss["source"] = source
    rss["branch"] = "RSS"

    rtt = estimate_rtt_positions(
        rtt_queries,
        test_rps,
        loss="linear",
        huber_scale=None,
    )
    rtt["source"] = source
    rtt["branch"] = "RTT"

    aligned = align_estimates(rss, rtt)
    hybrid = fuse_aligned(aligned, float(frozen["hybrid"]["alpha_RSS"]))
    hybrid["source"] = source
    hybrid["branch"] = "HYBRID"
    return {"RSS": rss, "RTT": rtt, "HYBRID": hybrid}


def _source_metrics(results: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for source, branches in results.items():
        for branch, estimates in branches.items():
            parts.append(
                summarize_positioning(
                    estimates,
                    source=source,
                    branch=branch,
                    method=str(estimates["method"].iloc[0]),
                )
            )
    return pd.concat(parts, ignore_index=True)


def _paired_position_distances(
    measured: pd.DataFrame, twin: pd.DataFrame, branch: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = [
        "scenario",
        "rp_key",
        "estimate_x_m",
        "estimate_y_m",
        "success",
        "failure_reason",
    ]
    paired = measured[columns].merge(
        twin[columns],
        on=["scenario", "rp_key"],
        how="outer",
        suffixes=("_measured", "_twin"),
        validate="one_to_one",
    )
    paired["success_measured"] = paired["success_measured"].fillna(False).astype(bool)
    paired["success_twin"] = paired["success_twin"].fillna(False).astype(bool)
    both = paired["success_measured"] & paired["success_twin"]
    paired["paired_position_distance_m"] = np.nan
    paired.loc[both, "paired_position_distance_m"] = np.sqrt(
        (paired.loc[both, "estimate_x_m_measured"] - paired.loc[both, "estimate_x_m_twin"]) ** 2
        + (paired.loc[both, "estimate_y_m_measured"] - paired.loc[both, "estimate_y_m_twin"]) ** 2
    )
    paired["joint_status"] = np.select(
        [
            paired["success_measured"] & paired["success_twin"],
            paired["success_measured"] & ~paired["success_twin"],
            ~paired["success_measured"] & paired["success_twin"],
        ],
        ["both_success", "measured_only_success", "twin_only_success"],
        default="both_failed",
    )
    paired["branch"] = branch

    rows: list[dict] = []
    for scenario, group in paired.groupby("scenario", sort=True):
        distances = group.loc[
            group["joint_status"] == "both_success", "paired_position_distance_m"
        ].to_numpy(dtype=float)
        rows.append(
            {
                "scope": "scenario",
                "scenario": scenario,
                "branch": branch,
                "n_total_rps": int(len(group)),
                "n_both_positions": int(len(distances)),
                "paired_position_RMSE_m": float(np.sqrt(np.mean(distances**2))) if len(distances) else np.nan,
                "paired_position_median_m": float(np.median(distances)) if len(distances) else np.nan,
                "paired_position_P95_m": float(np.percentile(distances, 95)) if len(distances) else np.nan,
            }
        )
    scenario_metrics = pd.DataFrame(rows)
    macro = {
        "scope": "scenario_macro",
        "scenario": "ALL",
        "branch": branch,
        "n_total_rps": int(scenario_metrics["n_total_rps"].sum()),
        "n_both_positions": int(scenario_metrics["n_both_positions"].sum()),
        "paired_position_RMSE_m": float(scenario_metrics["paired_position_RMSE_m"].mean()),
        "paired_position_median_m": float(scenario_metrics["paired_position_median_m"].mean()),
        "paired_position_P95_m": float(scenario_metrics["paired_position_P95_m"].mean()),
    }
    return paired, pd.concat([scenario_metrics, pd.DataFrame([macro])], ignore_index=True)


def _failure_comparison(paired_positions: pd.DataFrame) -> pd.DataFrame:
    observed = (
        paired_positions.groupby(["branch", "scenario", "joint_status"])
        .size()
        .rename("count")
    )
    complete_index = pd.MultiIndex.from_product(
        [
            ["RSS", "RTT", "HYBRID"],
            sorted(paired_positions["scenario"].unique()),
            ["both_success", "measured_only_success", "twin_only_success", "both_failed"],
        ],
        names=["branch", "scenario", "joint_status"],
    )
    return observed.reindex(complete_index, fill_value=0).reset_index()


def _failure_reason_counts(all_estimates: pd.DataFrame) -> pd.DataFrame:
    work = all_estimates.copy()
    work["failure_reason"] = work["failure_reason"].fillna("").replace("", "success")
    return (
        work.groupby(["source", "branch", "scenario", "failure_reason"])
        .size()
        .reset_index(name="count")
    )


def _save(frame: pd.DataFrame, name: str) -> Path:
    path = OUTPUT_DIR / name
    frame.to_csv(path, index=False)
    return path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frozen, cp2_config = load_and_verify_frozen_configuration()
    print("[cp2_fidelity] Loading authorized official-test and seed-22 inputs...", flush=True)
    prepared = prepare_cp2_test_data(REFERENCE_REPO)
    rss_reference = pd.read_csv(RSS_REFERENCE_PATH)

    results: dict[str, dict[str, pd.DataFrame]] = {}
    for source, rss_queries, rtt_queries in [
        ("measured", prepared.measured_rss, prepared.measured_rtt),
        ("twin", prepared.twin_rss, prepared.twin_rtt),
    ]:
        print(f"[cp2_fidelity] Running frozen branches for {source}...", flush=True)
        results[source] = run_frozen_positioning(
            source=source,
            rss_queries=rss_queries,
            rtt_queries=rtt_queries,
            test_rps=prepared.test_rps,
            rss_reference=rss_reference,
            frozen=frozen,
        )

    estimate_parts: list[pd.DataFrame] = []
    for source in ("measured", "twin"):
        for branch in ("RSS", "RTT", "HYBRID"):
            enriched = add_positioning_error(results[source][branch])
            results[source][branch] = enriched
            estimate_parts.append(enriched)
    all_estimates = pd.concat(estimate_parts, ignore_index=True)
    source_metrics = _source_metrics(results)

    paired_parts: list[pd.DataFrame] = []
    fidelity_parts: list[pd.DataFrame] = []
    for branch in ("RSS", "RTT", "HYBRID"):
        paired, fidelity = _paired_position_distances(
            results["measured"][branch], results["twin"][branch], branch
        )
        paired_parts.append(paired)
        fidelity_parts.append(fidelity)
    paired_positions = pd.concat(paired_parts, ignore_index=True)
    fidelity_metrics = pd.concat(fidelity_parts, ignore_index=True)

    _save(prepared.link_audit, "link_domain_and_validity_audit.csv")
    _save(all_estimates, "positioning_estimates_all_sources.csv")
    _save(source_metrics, "positioning_metrics_by_source.csv")
    _save(paired_positions, "paired_position_estimates.csv")
    _save(fidelity_metrics, "paired_position_fidelity_metrics.csv")
    _save(_failure_comparison(paired_positions), "failure_comparison.csv")
    _save(_failure_reason_counts(all_estimates), "failure_reasons.csv")

    manifest = {
        "checkpoint": 2,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": "python experiments/run_cp2_positioning_fidelity.py",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "cp2_config_sha256": _sha256(CP2_CONFIG_PATH),
        "frozen_cp1_config_sha256": _sha256(CP1_CONFIG_PATH),
        "rss_reference_sha256": _sha256(RSS_REFERENCE_PATH),
        "inputs": [
            {"path": str(path.relative_to(REFERENCE_REPO)), "sha256": _sha256(path)}
            for path in prepared.input_paths
        ],
        "implementation_files": [
            {
                "path": str(path.relative_to(WORKSPACE)),
                "sha256": _sha256(path),
            }
            for path in [
                WORKSPACE / "positioning" / "cp2_data.py",
                WORKSPACE / "experiments" / "run_cp2_positioning_fidelity.py",
                WORKSPACE / "tests" / "test_cp2_positioning_fidelity.py",
            ]
        ],
        "selection_or_calibration_performed": False,
        "link_visibility_claimed": False,
        "effective_configuration": cp2_config,
    }
    (OUTPUT_DIR / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"[cp2_fidelity] Saved CP2 outputs to {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
