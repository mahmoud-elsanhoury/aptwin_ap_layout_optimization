# ============================================================
# experiments/freeze_cp8_relocation_official_test_population.py
# ------------------------------------------------------------
# Purpose:
# - Perform the authorized one-time official-test positioning execution.
# - Freeze observed link identities and the all-condition success population.
#
# Scientific protocol:
# - Freeze execution code before the first official-test read.
# - Save positions and success flags without computing positioning errors.
# - Freeze population membership before numerical error outcomes are inspected.
# ============================================================

"""Generate frozen CP8 official-test estimates and comparison populations."""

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
REFERENCE_REPO = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.freeze_cp8_relocation_official_test_preflight import (  # noqa: E402
    CONFIG_PATH,
    OUTPUT_DIR,
    SELECTION_DIR,
    VECTOR_FLOORPLAN,
    load_json,
    protected_path,
    save_json,
    sha256_file,
)
from planning.relocation_official_test import (  # noqa: E402
    freeze_common_test_population,
)
from planning.relocation_validation_selection import (  # noqa: E402
    relocate_observed_links,
)
from positioning.cp2_data import (  # noqa: E402
    GEOMETRY_TEST_RELATIVE_PATH,
    RAW_TEST_PATHS,
    _aggregate_measured_modality,
    _extract_test_population_and_ap_mapping,
)
from positioning.heldout_map_synthesis import (  # noqa: E402
    attach_model_features,
    load_best_booster,
)
from positioning.relocation_compatible_validation import (  # noqa: E402
    build_positioning_conditions,
    load_wall_geometries,
    observed_link_keys,
    predict_observed_heldout_links,
)
from positioning.unseen_ap_validation import (  # noqa: E402
    prepare_cp6_data,
    run_frozen_positioning_branches,
)


def log(message: str) -> None:
    print(f"[cp8_official_population] {message}", flush=True)


def verify_pretest_freeze(config: dict[str, Any]) -> dict[str, Any]:
    manifest_path = OUTPUT_DIR / "pretest_freeze_manifest.json"
    manifest = load_json(manifest_path)
    if manifest.get("status") != "frozen_authorized_for_one_time_official_test_access":
        raise RuntimeError("Complete CP8 pre-test freeze is not authorized")
    if manifest.get("official_test_artifacts_accessed") is not False:
        raise RuntimeError("Pre-test freeze unexpectedly accessed official test")
    if manifest.get("positioning_error_outcomes_computed_or_inspected") is not False:
        raise RuntimeError("Pre-test freeze unexpectedly computed outcomes")
    if sha256_file(CONFIG_PATH) != manifest["config_sha256"]:
        raise RuntimeError("Frozen official-test configuration changed")
    for label, expected in manifest["protected_sha256"].items():
        if sha256_file(protected_path(label)) != expected:
            raise RuntimeError(f"Protected identity changed after preflight: {label}")
    for relative, expected in manifest["frozen_model_sha256"].items():
        if sha256_file(PROJECT_ROOT / relative) != expected:
            raise RuntimeError(f"Frozen model changed after preflight: {relative}")
    return manifest


def freeze_execution_code(pretest_manifest: dict[str, Any]) -> dict[str, Any]:
    path = OUTPUT_DIR / "execution_code_freeze_manifest.json"
    if path.exists():
        raise FileExistsError(f"Official-test execution code is already frozen: {path}")
    implementation = {
        "experiments/freeze_cp8_relocation_official_test_population.py": sha256_file(
            Path(__file__)
        ),
        "planning/relocation_official_test.py": sha256_file(
            PROJECT_ROOT / "planning" / "relocation_official_test.py"
        ),
        "tests/test_cp8_relocation_official_test.py": sha256_file(
            PROJECT_ROOT / "tests" / "test_cp8_relocation_official_test.py"
        ),
    }
    payload = {
        "checkpoint": "8_official_test",
        "stage": "execution_code_freeze_before_official_test_read",
        "status": "frozen",
        "pretest_freeze_manifest_sha256": sha256_file(
            OUTPUT_DIR / "pretest_freeze_manifest.json"
        ),
        "config_sha256": pretest_manifest["config_sha256"],
        "implementation_sha256": implementation,
        "official_test_artifacts_accessed": False,
        "positioning_error_outcomes_computed_or_inspected": False,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    save_json(path, payload)
    return payload


def load_official_measured_test(
    scenarios: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[Path]]:
    """Load only measured official-test data; never load saved twin predictions."""
    geometry_path = REFERENCE_REPO / GEOMETRY_TEST_RELATIVE_PATH
    geometry = pd.read_csv(geometry_path)
    test_rps, ap_mapping = _extract_test_population_and_ap_mapping(geometry)
    test_rps = test_rps.loc[test_rps["scenario"].isin(scenarios)].reset_index(drop=True)
    ap_mapping = ap_mapping.loc[ap_mapping["scenario"].isin(scenarios)].reset_index(drop=True)
    rss_parts: list[pd.DataFrame] = []
    rtt_parts: list[pd.DataFrame] = []
    input_paths = [geometry_path]
    for scenario in scenarios:
        raw_path = REFERENCE_REPO / RAW_TEST_PATHS[scenario]
        raw = pd.read_csv(raw_path, low_memory=False)
        expected_rps = set(test_rps.loc[test_rps["scenario"] == scenario, "rp_key"])
        rss_parts.append(
            _aggregate_measured_modality(
                raw,
                scenario,
                ap_mapping,
                expected_rps,
                modality="RSS",
            )
        )
        rtt_parts.append(
            _aggregate_measured_modality(
                raw,
                scenario,
                ap_mapping,
                expected_rps,
                modality="RTT",
            )
        )
        input_paths.append(raw_path)
    rss = pd.concat(rss_parts, ignore_index=True).sort_values(
        ["scenario", "rp_key", "AP_id_raw"], kind="stable"
    ).reset_index(drop=True)
    rtt = pd.concat(rtt_parts, ignore_index=True).sort_values(
        ["scenario", "rp_key", "AP_id_raw"], kind="stable"
    ).reset_index(drop=True)
    return rss, rtt, test_rps, input_paths


def frozen_domain_frame(
    frame: pd.DataFrame,
    *,
    scenario: str,
    ap_id: int,
    domain: str,
) -> pd.DataFrame:
    selected = frame.loc[
        (frame["scenario"].astype(str) == str(scenario))
        & (frame["AP_id_raw"].astype(int) == int(ap_id))
    ][
        [
            "scenario",
            "rp_key",
            "AP_id_raw",
            "RX_x",
            "RX_y",
            "AP_x",
            "AP_y",
            "RP_x_m",
            "RP_y_m",
            "AP_x_m",
            "AP_y_m",
        ]
    ].copy()
    selected.insert(1, "link_domain", str(domain))
    if selected.duplicated(["scenario", "rp_key", "AP_id_raw"]).any():
        raise RuntimeError("Frozen official-test structural domain contains duplicates")
    return selected.sort_values("rp_key", kind="stable").reset_index(drop=True)


def main() -> None:
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    config = load_json(CONFIG_PATH)
    pretest_manifest = verify_pretest_freeze(config)
    code_freeze = freeze_execution_code(pretest_manifest)
    scenarios = [item["scenario"] for item in config["frozen_relocations"]]
    seeds = config["models"]["seeds"]
    frozen_positioning = load_json(
        PROJECT_ROOT / "outputs" / "cp1" / "frozen_positioning_config.json"
    )

    # This is the first authorized official-test read in CP8.
    log("Opening measured official-test data for the one-time frozen evaluation...")
    measured_rss, measured_rtt, test_rps, official_paths = load_official_measured_test(
        scenarios
    )
    if test_rps["scenario"].nunique() != 5 or set(test_rps["scenario"]) != set(scenarios):
        raise RuntimeError("Official-test scenario population differs from the frozen set")
    prepared = prepare_cp6_data(REFERENCE_REPO)
    reference_map = pd.read_csv(
        PROJECT_ROOT / config["RSS_reference_map"]["measured_source"]
    )
    features = config["models"]["features"]
    reference_features = attach_model_features(
        reference_map,
        prepared.xgb_train_joint_geometry,
        features,
    )
    model_inventory = pd.read_csv(SELECTION_DIR / "frozen_model_inventory.csv")
    walls = load_wall_geometries(VECTOR_FLOORPLAN)

    # Freeze observed structural domains before any synthesized positioning run.
    domain_frames: list[pd.DataFrame] = []
    for relocation in config["frozen_relocations"]:
        scenario = str(relocation["scenario"])
        ap_id = int(relocation["selected_AP_id"])
        domain_frames.extend(
            [
                frozen_domain_frame(
                    reference_features,
                    scenario=scenario,
                    ap_id=ap_id,
                    domain="training_reference_RSS",
                ),
                frozen_domain_frame(
                    measured_rss,
                    scenario=scenario,
                    ap_id=ap_id,
                    domain="official_test_query_RSS",
                ),
                frozen_domain_frame(
                    measured_rtt,
                    scenario=scenario,
                    ap_id=ap_id,
                    domain="official_test_query_RTT",
                ),
            ]
        )
    domains = pd.concat(domain_frames, ignore_index=True)
    domain_path = OUTPUT_DIR / "frozen_test_observed_link_domains.csv"
    domains.to_csv(domain_path, index=False)

    estimate_frames: list[pd.DataFrame] = []
    synthesis_audit_rows: list[dict[str, Any]] = []
    booster_cache: dict[tuple[str, int, int, str], Any] = {}
    for relocation in config["frozen_relocations"]:
        scenario = str(relocation["scenario"])
        ap_id = int(relocation["selected_AP_id"])
        log(f"Positioning frozen official-test conditions for {scenario}/AP{ap_id}...")
        scenario_rps = test_rps.loc[test_rps["scenario"] == scenario].reset_index(drop=True)
        reference_all = reference_features.loc[
            reference_features["scenario"].astype(str) == scenario
        ].reset_index(drop=True)
        rss_query_all = measured_rss.loc[
            measured_rss["scenario"].astype(str) == scenario
        ].reset_index(drop=True)
        rtt_query_all = measured_rtt.loc[
            measured_rtt["scenario"].astype(str) == scenario
        ].reset_index(drop=True)
        measured = run_frozen_positioning_branches(
            reference_all,
            rss_query_all,
            rtt_query_all,
            scenario_rps,
            frozen_positioning,
        )["HYBRID"]
        measured.insert(0, "seed", -1)
        measured.insert(0, "condition", "measured_original")
        measured.insert(0, "candidate_id", str(relocation["candidate_id"]))
        measured.insert(0, "selected_AP_id", ap_id)
        estimate_frames.append(measured)

        reference_heldout = reference_all.loc[
            reference_all["AP_id_raw"].astype(int) == ap_id
        ].reset_index(drop=True)
        rss_query_heldout = rss_query_all.loc[
            rss_query_all["AP_id_raw"].astype(int) == ap_id
        ].reset_index(drop=True)
        rtt_query_heldout = rtt_query_all.loc[
            rtt_query_all["AP_id_raw"].astype(int) == ap_id
        ].reset_index(drop=True)
        expected_domains = {
            "reference_RSS": observed_link_keys(reference_heldout),
            "query_RSS": observed_link_keys(rss_query_heldout),
            "query_RTT": observed_link_keys(rtt_query_heldout),
        }

        for condition, x_field, y_field in [
            ("twin_origin", "original_x_grid", "original_y_grid"),
            ("frozen_relocation", "relocated_x_grid", "relocated_y_grid"),
        ]:
            relocated_reference = relocate_observed_links(
                reference_heldout,
                candidate_x_grid=float(relocation[x_field]),
                candidate_y_grid=float(relocation[y_field]),
                walls_by_scenario=walls,
            )
            relocated_rss_query = relocate_observed_links(
                rss_query_heldout,
                candidate_x_grid=float(relocation[x_field]),
                candidate_y_grid=float(relocation[y_field]),
                walls_by_scenario=walls,
            )
            relocated_rtt_query = relocate_observed_links(
                rtt_query_heldout,
                candidate_x_grid=float(relocation[x_field]),
                candidate_y_grid=float(relocation[y_field]),
                walls_by_scenario=walls,
            )
            for seed in seeds:
                records = model_inventory.loc[
                    (model_inventory["scenario"].astype(str) == scenario)
                    & (model_inventory["heldout_AP_id"].astype(int) == ap_id)
                    & (model_inventory["seed"].astype(int) == int(seed))
                ]
                boosters: dict[str, Any] = {}
                for modality in ["RSS", "RTT"]:
                    record = records.loc[records["modality"].astype(str) == modality]
                    if len(record) != 1:
                        raise RuntimeError("Frozen CP8A model identity is incomplete")
                    row = record.iloc[0]
                    cache_key = (scenario, ap_id, int(seed), modality)
                    if cache_key not in booster_cache:
                        booster_cache[cache_key] = load_best_booster(
                            PROJECT_ROOT / str(row["best_model_path"]),
                            expected_rounds=int(row["best_iteration"]) + 1,
                        )
                    boosters[modality] = booster_cache[cache_key]
                ref_structural, twin_reference = predict_observed_heldout_links(
                    boosters["RSS"],
                    relocated_reference,
                    features,
                    modality="RSS",
                    split="training_reference",
                    seed=int(seed),
                )
                rss_structural, twin_rss = predict_observed_heldout_links(
                    boosters["RSS"],
                    relocated_rss_query,
                    features,
                    modality="RSS",
                    split="official_test_query",
                    seed=int(seed),
                )
                rtt_structural, twin_rtt = predict_observed_heldout_links(
                    boosters["RTT"],
                    relocated_rtt_query,
                    features,
                    modality="RTT",
                    split="official_test_query",
                    seed=int(seed),
                )
                domain_match = (
                    observed_link_keys(ref_structural) == expected_domains["reference_RSS"]
                    and observed_link_keys(rss_structural) == expected_domains["query_RSS"]
                    and observed_link_keys(rtt_structural) == expected_domains["query_RTT"]
                )
                if not domain_match:
                    raise RuntimeError("Synthesized official-test structural domain changed")
                conditions, source_audit = build_positioning_conditions(
                    reference_all,
                    rss_query_all,
                    rtt_query_all,
                    twin_reference,
                    twin_rss,
                    twin_rtt,
                    ap_id=ap_id,
                )
                if source_audit["n_C_measured_heldout_values"] != 0:
                    raise RuntimeError("Twin official-test condition contains measured AP value")
                reference_c, rss_c, rtt_c = conditions["C_twin"]
                hybrid = run_frozen_positioning_branches(
                    reference_c,
                    rss_c,
                    rtt_c,
                    scenario_rps,
                    frozen_positioning,
                )["HYBRID"]
                hybrid.insert(0, "seed", int(seed))
                hybrid.insert(0, "condition", condition)
                hybrid.insert(0, "candidate_id", str(relocation["candidate_id"]))
                hybrid.insert(0, "selected_AP_id", ap_id)
                estimate_frames.append(hybrid)
                synthesis_audit_rows.append(
                    {
                        "scenario": scenario,
                        "selected_AP_id": ap_id,
                        "candidate_id": str(relocation["candidate_id"]),
                        "condition": condition,
                        "seed": int(seed),
                        "structural_link_domains_match": domain_match,
                        "n_reference_RSS_structural_links": int(len(ref_structural)),
                        "n_query_RSS_structural_links": int(len(rss_structural)),
                        "n_query_RTT_structural_links": int(len(rtt_structural)),
                        "n_reference_RSS_positioning_unusable": int(
                            (~ref_structural["positioning_usable"].astype(bool)).sum()
                        ),
                        "n_query_RSS_positioning_unusable": int(
                            (~rss_structural["positioning_usable"].astype(bool)).sum()
                        ),
                        "n_query_RTT_sentinel_unusable": int(
                            (~rtt_structural["positioning_usable"].astype(bool)).sum()
                        ),
                        "n_query_RTT_nonpositive": int(
                            (
                                rtt_structural["prediction_finite"].astype(bool)
                                & (rtt_structural["predicted_value"].astype(float) <= 0.0)
                            ).sum()
                        ),
                        "n_C_measured_heldout_values": int(
                            source_audit["n_C_measured_heldout_values"]
                        ),
                    }
                )

    estimates = pd.concat(estimate_frames, ignore_index=True).sort_values(
        ["scenario", "condition", "seed", "rp_key"], kind="stable"
    ).reset_index(drop=True)
    population = freeze_common_test_population(estimates, test_rps)
    estimates_path = OUTPUT_DIR / "test_positioning_estimates_without_errors.csv"
    population_path = OUTPUT_DIR / "frozen_test_comparison_population.csv"
    audit_path = OUTPUT_DIR / "test_synthesis_validity_audit.csv"
    estimates.to_csv(estimates_path, index=False)
    population.to_csv(population_path, index=False)
    pd.DataFrame(synthesis_audit_rows).to_csv(audit_path, index=False)
    official_inputs = [
        {
            "path": str(path.relative_to(REFERENCE_REPO)),
            "sha256": sha256_file(path),
        }
        for path in official_paths
    ]
    manifest = {
        "checkpoint": "8_official_test",
        "stage": "official_test_positioning_and_population_freeze",
        "status": "complete_population_frozen_before_error_inspection",
        "command": " ".join(sys.argv),
        "started_utc": started_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": float(time.perf_counter() - started),
        "pretest_freeze_manifest_sha256": code_freeze[
            "pretest_freeze_manifest_sha256"
        ],
        "execution_code_freeze_manifest_sha256": sha256_file(
            OUTPUT_DIR / "execution_code_freeze_manifest.json"
        ),
        "official_test_inputs": official_inputs,
        "saved_legacy_AP_Twin_test_predictions_accessed": False,
        "office_raw_test_data_accessed": False,
        "official_test_artifacts_accessed": True,
        "positioning_error_metrics_computed_or_inspected": False,
        "candidate_or_AP_reselection_performed": False,
        "models_trained_tuned_or_selected": 0,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "platform": platform.platform(),
        },
        "output_rows": {
            "frozen_test_observed_link_domains.csv": int(len(domains)),
            "test_positioning_estimates_without_errors.csv": int(len(estimates)),
            "frozen_test_comparison_population.csv": int(len(population)),
            "test_synthesis_validity_audit.csv": int(len(synthesis_audit_rows)),
        },
        "output_sha256": {
            "frozen_test_observed_link_domains.csv": sha256_file(domain_path),
            "test_positioning_estimates_without_errors.csv": sha256_file(estimates_path),
            "frozen_test_comparison_population.csv": sha256_file(population_path),
            "test_synthesis_validity_audit.csv": sha256_file(audit_path),
        },
    }
    save_json(OUTPUT_DIR / "population_freeze_manifest.json", manifest)
    log("Official-test comparison population frozen; no error metric was inspected")


if __name__ == "__main__":
    main()
