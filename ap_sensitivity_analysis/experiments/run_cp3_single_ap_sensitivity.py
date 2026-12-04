# ============================================================
# experiments/run_cp3_single_ap_sensitivity.py
# ------------------------------------------------------------
# Purpose:
# - Quantify positioning changes after removing each existing AP.
# - Test measured-versus-AP-Twin AP-sensitivity rank agreement.
#
# Scientific protocol:
# - Reuse the frozen CP1 methods and CP2 official-test preparation unchanged.
# - Remove APs from positioning inputs only, independently by scenario.
# - Compute error changes on paired successful RPs and failures separately.
# - Do not retrain, select, tune, calibrate, or predict link visibility.
#
# Outputs:
# - outputs/cp3/all_ap_baseline_metrics.csv
# - outputs/cp3/per_ap_sensitivity_measured.csv
# - outputs/cp3/per_ap_sensitivity_twin.csv
# - outputs/cp3/measured_twin_ap_ranking_comparison.csv
# - outputs/cp3/rank_agreement_by_scenario_branch.csv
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

from experiments.run_cp2_positioning_fidelity import (  # noqa: E402
    load_and_verify_frozen_configuration,
    run_frozen_positioning,
)
from positioning.ap_sensitivity import (  # noqa: E402
    compare_sensitivity_rankings,
    compute_paired_sensitivity,
    remove_scenario_ap,
)
from positioning.cp2_data import (  # noqa: E402
    PREDICTION_RELATIVE_PATH,
    prepare_cp2_test_data,
)
from positioning.data_preparation import SCENARIO_SCALES_M_PER_GRID_UNIT  # noqa: E402
from positioning.metrics import summarize_positioning  # noqa: E402


CP3_CONFIG_PATH = WORKSPACE / "config" / "cp3_single_ap_sensitivity.json"
CP1_CONFIG_PATH = WORKSPACE / "outputs" / "cp1" / "frozen_positioning_config.json"
CP2_CONFIG_PATH = WORKSPACE / "config" / "cp2_positioning_fidelity.json"
CP2_DATA_MODULE_PATH = WORKSPACE / "positioning" / "cp2_data.py"
CP2_RUNNER_PATH = WORKSPACE / "experiments" / "run_cp2_positioning_fidelity.py"
CP2_BASELINE_PATH = WORKSPACE / "outputs" / "cp2" / "positioning_estimates_all_sources.csv"
RSS_REFERENCE_PATH = WORKSPACE / "outputs" / "cp1" / "rss_geometry_train.csv"
OUTPUT_DIR = WORKSPACE / "outputs" / "cp3"
BRANCHES = ("RSS", "RTT", "HYBRID")
SOURCES = ("measured", "twin")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_and_verify_configuration() -> tuple[dict, dict, dict]:
    cp3 = json.loads(CP3_CONFIG_PATH.read_text(encoding="utf-8"))
    protected = {
        "frozen_cp1_config_sha256": CP1_CONFIG_PATH,
        "frozen_cp2_config_sha256": CP2_CONFIG_PATH,
        "frozen_cp2_data_module_sha256": CP2_DATA_MODULE_PATH,
        "frozen_cp2_positioning_runner_sha256": CP2_RUNNER_PATH,
        "frozen_cp2_baseline_estimates_sha256": CP2_BASELINE_PATH,
    }
    for config_key, path in protected.items():
        actual = _sha256(path)
        if actual != cp3[config_key]:
            raise RuntimeError(
                f"Protected CP1/CP2 artifact changed: {path}; "
                f"actual={actual}, expected={cp3[config_key]}"
            )
    frozen, cp2 = load_and_verify_frozen_configuration()
    if cp3["branches"] != list(BRANCHES) or cp3["sources"] != list(SOURCES):
        raise RuntimeError("CP3 source or branch configuration differs from approval")
    return frozen, cp2, cp3


def _build_existing_ap_inventory() -> pd.DataFrame:
    """Use the verified saved prediction-link domain to enumerate existing APs."""
    path = REFERENCE_REPO / PREDICTION_RELATIVE_PATH
    columns = ["scenario", "AP_id_raw", "AP_x", "AP_y"]
    predictions = pd.read_csv(path, usecols=columns)
    inventory = predictions.drop_duplicates().copy()
    counts = inventory.groupby(["scenario", "AP_id_raw"]).size()
    if (counts != 1).any():
        raise RuntimeError("An existing scenario/AP ID maps to multiple coordinates")
    inventory["scale_m_per_grid_unit"] = inventory["scenario"].map(
        SCENARIO_SCALES_M_PER_GRID_UNIT
    )
    if inventory["scale_m_per_grid_unit"].isna().any():
        raise RuntimeError("An existing AP has no approved coordinate scale")
    inventory["AP_x_m"] = inventory["AP_x"] * inventory["scale_m_per_grid_unit"]
    inventory["AP_y_m"] = inventory["AP_y"] * inventory["scale_m_per_grid_unit"]
    return inventory.sort_values(["scenario", "AP_id_raw"]).reset_index(drop=True)


def _verify_input_ap_domain(prepared, inventory: pd.DataFrame) -> None:
    expected = set(map(tuple, inventory[["scenario", "AP_id_raw"]].to_numpy()))
    frames = [
        prepared.measured_rss,
        prepared.measured_rtt,
        prepared.twin_rss,
        prepared.twin_rtt,
    ]
    available = set()
    for frame in frames:
        available.update(map(tuple, frame[["scenario", "AP_id_raw"]].drop_duplicates().to_numpy()))
    extra = available.difference(expected)
    missing = expected.difference(available)
    if extra or missing:
        raise RuntimeError(
            f"Prepared/input AP domain differs from saved links: extra={extra}, missing={missing}"
        )


def _verify_recomputed_baseline(
    results: dict[str, dict[str, pd.DataFrame]],
) -> None:
    """Prove the CP3 all-AP run reproduces the frozen CP2 saved estimates."""
    saved = pd.read_csv(CP2_BASELINE_PATH)
    keys = ["scenario", "rp_key"]
    numeric = ["true_x_m", "true_y_m", "estimate_x_m", "estimate_y_m"]
    for source in SOURCES:
        for branch in BRANCHES:
            expected = saved.loc[
                (saved["source"] == source) & (saved["branch"] == branch),
                keys + numeric + ["success"],
            ]
            actual = results[source][branch][keys + numeric + ["success"]]
            merged = expected.merge(
                actual,
                on=keys,
                how="outer",
                suffixes=("_saved", "_recomputed"),
                validate="one_to_one",
                indicator=True,
            )
            if set(merged["_merge"].unique()) != {"both"}:
                raise RuntimeError(f"CP2 baseline population changed for {source}/{branch}")
            if not np.array_equal(
                merged["success_saved"].astype(bool),
                merged["success_recomputed"].astype(bool),
            ):
                raise RuntimeError(f"CP2 baseline success changed for {source}/{branch}")
            for column in numeric:
                if not np.allclose(
                    merged[f"{column}_saved"],
                    merged[f"{column}_recomputed"],
                    rtol=0.0,
                    atol=1e-12,
                    equal_nan=True,
                ):
                    raise RuntimeError(
                        f"CP2 baseline {column} changed for {source}/{branch}"
                    )


def _baseline_metrics(
    results: dict[str, dict[str, pd.DataFrame]],
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for source in SOURCES:
        for branch in BRANCHES:
            summary = summarize_positioning(
                results[source][branch], source=source, branch=branch
            )
            parts.append(summary.loc[summary["scope"] == "scenario"])
    return pd.concat(parts, ignore_index=True).sort_values(
        ["source", "scenario", "branch"]
    )


def _run_source_ablations(
    *,
    source: str,
    rss_queries: pd.DataFrame,
    rtt_queries: pd.DataFrame,
    test_rps: pd.DataFrame,
    rss_reference: pd.DataFrame,
    inventory: pd.DataFrame,
    baseline: dict[str, pd.DataFrame],
    frozen: dict,
) -> pd.DataFrame:
    rows: list[dict] = []
    for scenario in sorted(inventory["scenario"].unique()):
        scenario_inventory = inventory.loc[inventory["scenario"] == scenario]
        scenario_rps = test_rps.loc[test_rps["scenario"] == scenario].copy()
        scenario_rss_queries = rss_queries.loc[rss_queries["scenario"] == scenario].copy()
        scenario_rtt_queries = rtt_queries.loc[rtt_queries["scenario"] == scenario].copy()
        scenario_rss_reference = rss_reference.loc[
            rss_reference["scenario"] == scenario
        ].copy()
        print(
            f"[cp3_sensitivity] {source}: {scenario} "
            f"({len(scenario_inventory)} AP removals)...",
            flush=True,
        )

        for ap in scenario_inventory.itertuples(index=False):
            ap_id = int(ap.AP_id_raw)
            removed = run_frozen_positioning(
                source=source,
                rss_queries=remove_scenario_ap(
                    scenario_rss_queries, scenario, ap_id
                ),
                rtt_queries=remove_scenario_ap(
                    scenario_rtt_queries, scenario, ap_id
                ),
                test_rps=scenario_rps,
                rss_reference=remove_scenario_ap(
                    scenario_rss_reference, scenario, ap_id
                ),
                frozen=frozen,
            )
            for branch in BRANCHES:
                baseline_scenario = baseline[branch].loc[
                    baseline[branch]["scenario"] == scenario
                ]
                metrics = compute_paired_sensitivity(
                    baseline_scenario,
                    removed[branch],
                )
                rows.append(
                    {
                        "source": source,
                        "scenario": scenario,
                        "branch": branch,
                        "AP_id_raw": ap_id,
                        "AP_x": float(ap.AP_x),
                        "AP_y": float(ap.AP_y),
                        "scale_m_per_grid_unit": float(ap.scale_m_per_grid_unit),
                        "AP_x_m": float(ap.AP_x_m),
                        "AP_y_m": float(ap.AP_y_m),
                        **metrics,
                    }
                )
    return pd.DataFrame(rows).sort_values(
        ["scenario", "branch", "AP_id_raw"]
    ).reset_index(drop=True)


def _save(frame: pd.DataFrame, name: str) -> Path:
    path = OUTPUT_DIR / name
    frame.to_csv(path, index=False)
    return path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frozen, cp2_config, cp3_config = _load_and_verify_configuration()
    print("[cp3_sensitivity] Loading frozen CP2 official-test inputs...", flush=True)
    prepared = prepare_cp2_test_data(REFERENCE_REPO)
    rss_reference = pd.read_csv(RSS_REFERENCE_PATH)
    inventory = _build_existing_ap_inventory()
    _verify_input_ap_domain(prepared, inventory)

    baseline_results: dict[str, dict[str, pd.DataFrame]] = {}
    source_inputs = {
        "measured": (prepared.measured_rss, prepared.measured_rtt),
        "twin": (prepared.twin_rss, prepared.twin_rtt),
    }
    print("[cp3_sensitivity] Recomputing and verifying all-AP baselines...", flush=True)
    for source in SOURCES:
        rss_queries, rtt_queries = source_inputs[source]
        baseline_results[source] = run_frozen_positioning(
            source=source,
            rss_queries=rss_queries,
            rtt_queries=rtt_queries,
            test_rps=prepared.test_rps,
            rss_reference=rss_reference,
            frozen=frozen,
        )
    _verify_recomputed_baseline(baseline_results)

    sensitivity: dict[str, pd.DataFrame] = {}
    for source in SOURCES:
        rss_queries, rtt_queries = source_inputs[source]
        sensitivity[source] = _run_source_ablations(
            source=source,
            rss_queries=rss_queries,
            rtt_queries=rtt_queries,
            test_rps=prepared.test_rps,
            rss_reference=rss_reference,
            inventory=inventory,
            baseline=baseline_results[source],
            frozen=frozen,
        )

    comparison, agreement = compare_sensitivity_rankings(
        sensitivity["measured"], sensitivity["twin"]
    )
    _save(_baseline_metrics(baseline_results), "all_ap_baseline_metrics.csv")
    _save(sensitivity["measured"], "per_ap_sensitivity_measured.csv")
    _save(sensitivity["twin"], "per_ap_sensitivity_twin.csv")
    _save(comparison, "measured_twin_ap_ranking_comparison.csv")
    _save(agreement, "rank_agreement_by_scenario_branch.csv")

    manifest = {
        "checkpoint": 3,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": "python experiments/run_cp3_single_ap_sensitivity.py",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "cp3_config_sha256": _sha256(CP3_CONFIG_PATH),
        "protected_artifacts": {
            "frozen_cp1_config_sha256": _sha256(CP1_CONFIG_PATH),
            "frozen_cp2_config_sha256": _sha256(CP2_CONFIG_PATH),
            "frozen_cp2_data_module_sha256": _sha256(CP2_DATA_MODULE_PATH),
            "frozen_cp2_positioning_runner_sha256": _sha256(CP2_RUNNER_PATH),
            "frozen_cp2_baseline_estimates_sha256": _sha256(CP2_BASELINE_PATH),
        },
        "rss_reference_sha256": _sha256(RSS_REFERENCE_PATH),
        "inputs": [
            {"path": str(path.relative_to(REFERENCE_REPO)), "sha256": _sha256(path)}
            for path in prepared.input_paths
        ],
        "existing_ap_inventory": {
            scenario: int(len(group))
            for scenario, group in inventory.groupby("scenario", sort=True)
        },
        "implementation_files": [
            {
                "path": str(path.relative_to(WORKSPACE)),
                "sha256": _sha256(path),
            }
            for path in [
                WORKSPACE / "positioning" / "ap_sensitivity.py",
                WORKSPACE / "experiments" / "run_cp3_single_ap_sensitivity.py",
                WORKSPACE / "tests" / "test_cp3_single_ap_sensitivity.py",
            ]
        ],
        "selection_retraining_or_calibration_performed": False,
        "link_visibility_claimed": False,
        "cp2_effective_configuration": cp2_config,
        "cp3_effective_configuration": cp3_config,
    }
    (OUTPUT_DIR / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    _load_and_verify_configuration()
    print(f"[cp3_sensitivity] Saved CP3 outputs to {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
