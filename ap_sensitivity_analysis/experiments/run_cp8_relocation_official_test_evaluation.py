# ============================================================
# experiments/run_cp8_relocation_official_test_evaluation.py
# ------------------------------------------------------------
# Purpose:
# - Compute final CP8 metrics after the common official-test RP freeze.
#
# Scientific protocol:
# - Read only the already-frozen test estimates and RP population.
# - Use no new selection, tuning, calibration, threshold, or population change.
# - Retain every fixed model seed and use scenario-macro equal weighting.
# ============================================================

"""Evaluate frozen CP8 official-test positions on the pre-frozen population."""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.freeze_cp8_relocation_official_test_preflight import (  # noqa: E402
    CONFIG_PATH,
    OUTPUT_DIR,
    load_json,
    save_json,
    sha256_file,
)
from planning.relocation_official_test import (  # noqa: E402
    ERROR_METRICS,
    aggregate_fixed_model_seeds,
    comparison_changes,
    condition_metrics_on_frozen_population,
    scenario_macro_metrics,
)


def log(message: str) -> None:
    print(f"[cp8_official_evaluation] {message}", flush=True)


def normalize_boolean(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    normalized = series.astype(str).str.strip().str.lower()
    if not set(normalized.unique()).issubset({"true", "false"}):
        raise RuntimeError("Unexpected archived boolean value")
    return normalized.map({"true": True, "false": False}).astype(bool)


def verify_population_freeze() -> dict[str, Any]:
    manifest_path = OUTPUT_DIR / "population_freeze_manifest.json"
    manifest = load_json(manifest_path)
    if manifest.get("status") != "complete_population_frozen_before_error_inspection":
        raise RuntimeError("Official-test comparison population is not frozen")
    if manifest.get("positioning_error_metrics_computed_or_inspected") is not False:
        raise RuntimeError("Population stage unexpectedly inspected error outcomes")
    if manifest.get("candidate_or_AP_reselection_performed") is not False:
        raise RuntimeError("Population stage unexpectedly changed a frozen decision")
    for filename, expected in manifest["output_sha256"].items():
        if sha256_file(OUTPUT_DIR / filename) != expected:
            raise RuntimeError(f"Frozen official-test input changed: {filename}")
    if sha256_file(CONFIG_PATH) != load_json(
        OUTPUT_DIR / "pretest_freeze_manifest.json"
    )["config_sha256"]:
        raise RuntimeError("Frozen official-test configuration changed")
    return manifest


def main() -> None:
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    if (OUTPUT_DIR / "test_metrics_by_condition_per_seed.csv").exists():
        raise FileExistsError("Final CP8 official-test metrics already exist")
    population_manifest = verify_population_freeze()
    log("Computing prespecified errors on the already-frozen test RP populations...")
    estimates = pd.read_csv(OUTPUT_DIR / "test_positioning_estimates_without_errors.csv")
    estimates["success"] = normalize_boolean(estimates["success"])
    population = pd.read_csv(OUTPUT_DIR / "frozen_test_comparison_population.csv")
    population["included_in_frozen_comparison_population"] = normalize_boolean(
        population["included_in_frozen_comparison_population"]
    )
    expected_scenarios = {
        item["scenario"] for item in load_json(CONFIG_PATH)["frozen_relocations"]
    }
    if set(estimates["scenario"].astype(str)) != expected_scenarios or (
        set(population["scenario"].astype(str)) != expected_scenarios
    ):
        raise RuntimeError("Frozen official-test scenario identity changed")
    if "office" in expected_scenarios:
        raise RuntimeError("Office must not be evaluated")

    scenario_metrics, failures = condition_metrics_on_frozen_population(
        estimates,
        population,
    )
    macro_metrics = scenario_macro_metrics(scenario_metrics)
    all_metrics = pd.concat([scenario_metrics, macro_metrics], ignore_index=True)
    scenario_changes = comparison_changes(scenario_metrics)
    macro_changes = comparison_changes(macro_metrics)
    all_changes = pd.concat([scenario_changes, macro_changes], ignore_index=True)

    model_metrics = all_metrics.loc[
        all_metrics["condition"].isin(["twin_origin", "frozen_relocation"])
    ].copy()
    model_summary = aggregate_fixed_model_seeds(
        model_metrics,
        group_columns=["scope", "scenario", "condition"],
        value_columns=[
            "n_failed_full_test_RPs",
            "failure_rate_full_test",
            *ERROR_METRICS,
        ],
    )
    comparison_summary = aggregate_fixed_model_seeds(
        all_changes,
        group_columns=["scope", "scenario", "comparison"],
        value_columns=[f"delta_{metric}" for metric in ERROR_METRICS],
    )

    tables = {
        "test_metrics_by_condition_per_seed.csv": all_metrics,
        "test_metrics_model_multiseed.csv": model_summary,
        "test_comparisons_per_seed.csv": all_changes,
        "test_comparisons_multiseed.csv": comparison_summary,
        "test_positioning_failures.csv": failures,
    }
    for filename, frame in tables.items():
        frame.to_csv(OUTPUT_DIR / filename, index=False)
    manifest = {
        "checkpoint": "8_official_test",
        "stage": "final_one_time_official_test_evaluation",
        "status": "complete",
        "command": " ".join(sys.argv),
        "started_utc": started_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": float(time.perf_counter() - started),
        "population_freeze_manifest_sha256": sha256_file(
            OUTPUT_DIR / "population_freeze_manifest.json"
        ),
        "population_input_sha256": population_manifest["output_sha256"],
        "implementation_sha256": {
            "experiments/run_cp8_relocation_official_test_evaluation.py": sha256_file(
                Path(__file__)
            ),
            "planning/relocation_official_test.py": sha256_file(
                PROJECT_ROOT / "planning" / "relocation_official_test.py"
            ),
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "platform": platform.platform(),
        },
        "frozen_population_redefined_after_error_inspection": False,
        "candidate_or_AP_reselection_performed": False,
        "model_training_tuning_recalibration_or_seed_selection": False,
        "positioning_or_link_domain_changed": False,
        "robustness_procedure_modified": False,
        "additional_candidate_evaluated": False,
        "output_rows": {name: int(len(frame)) for name, frame in tables.items()},
        "output_sha256": {
            name: sha256_file(OUTPUT_DIR / name) for name in tables
        },
    }
    save_json(OUTPUT_DIR / "run_manifest.json", manifest)
    log("Final CP8 official-test metrics saved; no adaptive action performed")


if __name__ == "__main__":
    main()
