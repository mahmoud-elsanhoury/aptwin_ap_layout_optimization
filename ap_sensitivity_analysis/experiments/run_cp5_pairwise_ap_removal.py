# ============================================================
# experiments/run_cp5_pairwise_ap_removal.py
# ------------------------------------------------------------
# Purpose:
# - Evaluate measured-versus-wall-context twin fidelity for every AP pair.
#
# Scientific protocol:
# - Reuse frozen CP1 positioning, CP2 data, and CP3 paired-RMSE helpers.
# - Remove every unordered pair of existing APs from positioning inputs only.
# - Rank only pairs causing zero new failures in both measured and twin data.
# - Retain and report every failure-causing pair without artificial penalties.
#
# Outputs:
# - outputs/cp5/pairwise_sensitivity_measured.csv
# - outputs/cp5/pairwise_sensitivity_twin.csv
# - outputs/cp5/pairwise_measured_twin_comparison.csv
# - outputs/cp5/pairwise_ranking_fidelity_by_scenario_branch.csv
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

from experiments.run_cp2_positioning_fidelity import run_frozen_positioning  # noqa: E402
from experiments.run_cp3_single_ap_sensitivity import (  # noqa: E402
    _build_existing_ap_inventory,
    _load_and_verify_configuration as load_and_verify_cp3_configuration,
    _verify_input_ap_domain,
    _verify_recomputed_baseline,
)
from positioning.ap_sensitivity import compute_paired_sensitivity  # noqa: E402
from positioning.cp2_data import prepare_cp2_test_data  # noqa: E402
from positioning.pairwise_sensitivity import (  # noqa: E402
    compare_pairwise_sensitivity,
    enumerate_unordered_ap_pairs,
    remove_scenario_ap_pair,
)


CP5_CONFIG_PATH = WORKSPACE / "config" / "cp5_pairwise_ap_removal.json"
CP1_CONFIG_PATH = WORKSPACE / "outputs" / "cp1" / "frozen_positioning_config.json"
CP2_CONFIG_PATH = WORKSPACE / "config" / "cp2_positioning_fidelity.json"
CP2_DATA_MODULE_PATH = WORKSPACE / "positioning" / "cp2_data.py"
CP2_RUNNER_PATH = WORKSPACE / "experiments" / "run_cp2_positioning_fidelity.py"
CP2_BASELINE_PATH = WORKSPACE / "outputs" / "cp2" / "positioning_estimates_all_sources.csv"
CP3_CONFIG_PATH = WORKSPACE / "config" / "cp3_single_ap_sensitivity.json"
CP3_SENSITIVITY_MODULE_PATH = WORKSPACE / "positioning" / "ap_sensitivity.py"
CP3_RUNNER_PATH = WORKSPACE / "experiments" / "run_cp3_single_ap_sensitivity.py"
RSS_REFERENCE_PATH = WORKSPACE / "outputs" / "cp1" / "rss_geometry_train.csv"
WALL_PREDICTION_PATH = (
    REFERENCE_REPO
    / "output_csvs"
    / "predictions"
    / "xgb_wall_context_seed22_geometry_test_predictions.csv"
)
OUTPUT_DIR = WORKSPACE / "outputs" / "cp5"
SOURCES = ("measured", "twin")
BRANCHES = ("RSS", "RTT", "HYBRID")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_and_verify_configuration() -> tuple[dict, dict]:
    cp5 = json.loads(CP5_CONFIG_PATH.read_text(encoding="utf-8"))
    protected = {
        "frozen_cp1_config_sha256": CP1_CONFIG_PATH,
        "frozen_cp2_config_sha256": CP2_CONFIG_PATH,
        "frozen_cp2_data_module_sha256": CP2_DATA_MODULE_PATH,
        "frozen_cp2_positioning_runner_sha256": CP2_RUNNER_PATH,
        "frozen_cp2_baseline_estimates_sha256": CP2_BASELINE_PATH,
        "frozen_cp3_config_sha256": CP3_CONFIG_PATH,
        "frozen_cp3_sensitivity_module_sha256": CP3_SENSITIVITY_MODULE_PATH,
        "frozen_cp3_runner_sha256": CP3_RUNNER_PATH,
        "wall_context_prediction_sha256": WALL_PREDICTION_PATH,
    }
    for config_key, path in protected.items():
        actual = _sha256(path)
        if actual != cp5[config_key]:
            raise RuntimeError(
                f"Protected frozen input changed: {path}; "
                f"actual={actual}, expected={cp5[config_key]}"
            )
    frozen, _, _ = load_and_verify_cp3_configuration()
    if cp5["sources"] != list(SOURCES) or cp5["branches"] != list(BRANCHES):
        raise RuntimeError("CP5 source or branch configuration differs from approval")
    return frozen, cp5


def _run_source_pairwise_ablations(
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
    retained_metrics = [
        "n_total_rps",
        "n_baseline_success",
        "n_removed_success",
        "n_paired_success",
        "n_newly_failed_rps",
        "baseline_paired_RMSE_m",
        "removed_paired_RMSE_m",
        "delta_RMSE_m",
    ]
    for scenario in sorted(inventory["scenario"].unique()):
        pairs = enumerate_unordered_ap_pairs(inventory, scenario)
        scenario_inventory = inventory.loc[
            inventory["scenario"] == scenario
        ].set_index("AP_id_raw")
        scenario_rps = test_rps.loc[test_rps["scenario"] == scenario].copy()
        scenario_rss_queries = rss_queries.loc[rss_queries["scenario"] == scenario].copy()
        scenario_rtt_queries = rtt_queries.loc[rtt_queries["scenario"] == scenario].copy()
        scenario_rss_reference = rss_reference.loc[
            rss_reference["scenario"] == scenario
        ].copy()
        print(
            f"[cp5_pairwise] {source}: {scenario} ({len(pairs)} unordered pairs)...",
            flush=True,
        )

        for pair_index, (ap_id_1, ap_id_2) in enumerate(pairs, start=1):
            removed = run_frozen_positioning(
                source=source,
                rss_queries=remove_scenario_ap_pair(
                    scenario_rss_queries, scenario, ap_id_1, ap_id_2
                ),
                rtt_queries=remove_scenario_ap_pair(
                    scenario_rtt_queries, scenario, ap_id_1, ap_id_2
                ),
                test_rps=scenario_rps,
                rss_reference=remove_scenario_ap_pair(
                    scenario_rss_reference, scenario, ap_id_1, ap_id_2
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
                ap_1 = scenario_inventory.loc[ap_id_1]
                ap_2 = scenario_inventory.loc[ap_id_2]
                rows.append(
                    {
                        "source": source,
                        "scenario": scenario,
                        "branch": branch,
                        "AP_id_1": int(ap_id_1),
                        "AP_id_2": int(ap_id_2),
                        "AP_1_x_m": float(ap_1.AP_x_m),
                        "AP_1_y_m": float(ap_1.AP_y_m),
                        "AP_2_x_m": float(ap_2.AP_x_m),
                        "AP_2_y_m": float(ap_2.AP_y_m),
                        **{name: metrics[name] for name in retained_metrics},
                    }
                )
            if len(pairs) >= 20 and (
                pair_index % 20 == 0 or pair_index == len(pairs)
            ):
                print(
                    f"[cp5_pairwise] {source}: {scenario} "
                    f"completed {pair_index}/{len(pairs)} pairs",
                    flush=True,
                )
    return pd.DataFrame(rows).sort_values(
        ["scenario", "branch", "AP_id_1", "AP_id_2"]
    ).reset_index(drop=True)


def _save(frame: pd.DataFrame, name: str) -> Path:
    path = OUTPUT_DIR / name
    frame.to_csv(path, index=False)
    return path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frozen, cp5_config = _load_and_verify_configuration()
    print("[cp5_pairwise] Loading frozen CP2 measured/twin test inputs...", flush=True)
    prepared = prepare_cp2_test_data(REFERENCE_REPO)
    rss_reference = pd.read_csv(RSS_REFERENCE_PATH)
    inventory = _build_existing_ap_inventory()
    _verify_input_ap_domain(prepared, inventory)

    source_inputs = {
        "measured": (prepared.measured_rss, prepared.measured_rtt),
        "twin": (prepared.twin_rss, prepared.twin_rtt),
    }
    baseline_results: dict[str, dict[str, pd.DataFrame]] = {}
    print("[cp5_pairwise] Recomputing and verifying all-AP baselines...", flush=True)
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
        sensitivity[source] = _run_source_pairwise_ablations(
            source=source,
            rss_queries=rss_queries,
            rtt_queries=rtt_queries,
            test_rps=prepared.test_rps,
            rss_reference=rss_reference,
            inventory=inventory,
            baseline=baseline_results[source],
            frozen=frozen,
        )

    comparison, ranking = compare_pairwise_sensitivity(
        sensitivity["measured"],
        sensitivity["twin"],
    )
    _save(sensitivity["measured"], "pairwise_sensitivity_measured.csv")
    _save(sensitivity["twin"], "pairwise_sensitivity_twin.csv")
    _save(comparison, "pairwise_measured_twin_comparison.csv")
    _save(ranking, "pairwise_ranking_fidelity_by_scenario_branch.csv")

    manifest = {
        "checkpoint": 5,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": "python experiments/run_cp5_pairwise_ap_removal.py",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "cp5_config_sha256": _sha256(CP5_CONFIG_PATH),
        "protected_inputs": {
            "frozen_cp1_config_sha256": _sha256(CP1_CONFIG_PATH),
            "frozen_cp2_config_sha256": _sha256(CP2_CONFIG_PATH),
            "frozen_cp2_data_module_sha256": _sha256(CP2_DATA_MODULE_PATH),
            "frozen_cp2_positioning_runner_sha256": _sha256(CP2_RUNNER_PATH),
            "frozen_cp2_baseline_estimates_sha256": _sha256(CP2_BASELINE_PATH),
            "frozen_cp3_config_sha256": _sha256(CP3_CONFIG_PATH),
            "frozen_cp3_sensitivity_module_sha256": _sha256(
                CP3_SENSITIVITY_MODULE_PATH
            ),
            "frozen_cp3_runner_sha256": _sha256(CP3_RUNNER_PATH),
            "wall_context_prediction_sha256": _sha256(WALL_PREDICTION_PATH),
        },
        "inputs": [
            {"path": str(path.relative_to(REFERENCE_REPO)), "sha256": _sha256(path)}
            for path in prepared.input_paths
        ],
        "unordered_pair_inventory": {
            scenario: len(enumerate_unordered_ap_pairs(inventory, scenario))
            for scenario in sorted(inventory["scenario"].unique())
        },
        "implementation_files": [
            {
                "path": str(path.relative_to(WORKSPACE)),
                "sha256": _sha256(path),
            }
            for path in [
                WORKSPACE / "positioning" / "pairwise_sensitivity.py",
                WORKSPACE / "experiments" / "run_cp5_pairwise_ap_removal.py",
                WORKSPACE / "tests" / "test_cp5_pairwise_ap_removal.py",
            ]
        ],
        "selection_retraining_or_calibration_performed": False,
        "effective_configuration": cp5_config,
    }
    (OUTPUT_DIR / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    _load_and_verify_configuration()
    print(f"[cp5_pairwise] Saved CP5 outputs to {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
