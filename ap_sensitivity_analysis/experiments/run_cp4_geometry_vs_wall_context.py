# ============================================================
# experiments/run_cp4_geometry_vs_wall_context.py
# ------------------------------------------------------------
# Purpose:
# - Compare geometry-only and wall-context AP-sensitivity fidelity.
#
# Scientific protocol:
# - Reuse measured and wall-context CP3 sensitivity outputs as frozen references.
# - Run the frozen CP3 ablation procedure only for geometry-only predictions.
# - Compare only Spearman rank correlation and highest-sensitivity AP agreement.
# - Preserve undefined cases; perform no model selection, tuning, or retraining.
#
# Outputs:
# - outputs/cp4/prediction_link_domain_audit.csv
# - outputs/cp4/geometry_only_all_ap_baseline_metrics.csv
# - outputs/cp4/geometry_only_per_ap_sensitivity.csv
# - outputs/cp4/representation_sensitivity_fidelity.csv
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
    _run_source_ablations,
)
from positioning.ap_sensitivity import compare_sensitivity_rankings  # noqa: E402
from positioning.cp2_data import prepare_cp2_test_data  # noqa: E402
from positioning.cp4_data import prepare_cp4_geometry_only_twin  # noqa: E402
from positioning.metrics import summarize_positioning  # noqa: E402


CP4_CONFIG_PATH = WORKSPACE / "config" / "cp4_geometry_vs_wall_context.json"
CP3_CONFIG_PATH = WORKSPACE / "config" / "cp3_single_ap_sensitivity.json"
CP3_SENSITIVITY_MODULE_PATH = WORKSPACE / "positioning" / "ap_sensitivity.py"
CP3_RUNNER_PATH = WORKSPACE / "experiments" / "run_cp3_single_ap_sensitivity.py"
CP3_MEASURED_PATH = WORKSPACE / "outputs" / "cp3" / "per_ap_sensitivity_measured.csv"
CP3_WALL_CONTEXT_PATH = WORKSPACE / "outputs" / "cp3" / "per_ap_sensitivity_twin.csv"
CP3_WALL_AGREEMENT_PATH = WORKSPACE / "outputs" / "cp3" / "rank_agreement_by_scenario_branch.csv"
RSS_REFERENCE_PATH = WORKSPACE / "outputs" / "cp1" / "rss_geometry_train.csv"
GEOMETRY_PREDICTION_PATH = (
    REFERENCE_REPO
    / "output_csvs"
    / "predictions"
    / "xgb_geom_only_seed22_geometry_test_predictions.csv"
)
WALL_PREDICTION_PATH = (
    REFERENCE_REPO
    / "output_csvs"
    / "predictions"
    / "xgb_wall_context_seed22_geometry_test_predictions.csv"
)
OUTPUT_DIR = WORKSPACE / "outputs" / "cp4"
BRANCHES = ("RSS", "RTT", "HYBRID")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_and_verify_configuration() -> tuple[dict, dict]:
    cp4 = json.loads(CP4_CONFIG_PATH.read_text(encoding="utf-8"))
    protected = {
        "frozen_cp3_config_sha256": CP3_CONFIG_PATH,
        "frozen_cp3_sensitivity_module_sha256": CP3_SENSITIVITY_MODULE_PATH,
        "frozen_cp3_runner_sha256": CP3_RUNNER_PATH,
        "measured_cp3_sensitivity_sha256": CP3_MEASURED_PATH,
        "wall_context_cp3_sensitivity_sha256": CP3_WALL_CONTEXT_PATH,
        "wall_context_cp3_rank_agreement_sha256": CP3_WALL_AGREEMENT_PATH,
        "geometry_only_prediction_sha256": GEOMETRY_PREDICTION_PATH,
        "wall_context_prediction_sha256": WALL_PREDICTION_PATH,
    }
    for config_key, path in protected.items():
        actual = _sha256(path)
        if actual != cp4[config_key]:
            raise RuntimeError(
                f"Protected CP3/CP4 input changed: {path}; "
                f"actual={actual}, expected={cp4[config_key]}"
            )
    frozen, _, _ = load_and_verify_cp3_configuration()
    if cp4["branches"] != list(BRANCHES):
        raise RuntimeError("CP4 branches differ from the frozen CP3 branches")
    return frozen, cp4


def _verify_geometry_ap_domain(
    geometry_rss: pd.DataFrame,
    geometry_rtt: pd.DataFrame,
    inventory: pd.DataFrame,
) -> None:
    expected = set(map(tuple, inventory[["scenario", "AP_id_raw"]].to_numpy()))
    available = set()
    for frame in (geometry_rss, geometry_rtt):
        available.update(
            map(tuple, frame[["scenario", "AP_id_raw"]].drop_duplicates().to_numpy())
        )
    if available != expected:
        raise RuntimeError(
            "Prepared geometry-only AP domain differs from the frozen CP3 domain: "
            f"extra={available - expected}, missing={expected - available}"
        )


def _geometry_baseline_metrics(
    baseline: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for branch in BRANCHES:
        summary = summarize_positioning(
            baseline[branch],
            source="geometry_only",
            branch=branch,
        )
        parts.append(summary.loc[summary["scope"] == "scenario"])
    return pd.concat(parts, ignore_index=True).sort_values(["scenario", "branch"])


def _highest_sensitivity_ap_set(
    frame: pd.DataFrame,
    scenario: str,
    branch: str,
) -> tuple[int, ...] | None:
    group = frame.loc[
        (frame["scenario"] == scenario) & (frame["branch"] == branch),
        ["AP_id_raw", "delta_RMSE_m"],
    ]
    finite = group.loc[np.isfinite(group["delta_RMSE_m"])]
    if finite.empty:
        return None
    maximum = finite["delta_RMSE_m"].max()
    return tuple(
        sorted(
            finite.loc[finite["delta_RMSE_m"] == maximum, "AP_id_raw"]
            .astype(int)
            .tolist()
        )
    )


def _format_ap_set(ap_set: tuple[int, ...] | None):
    if ap_set is None:
        return np.nan
    return ";".join(str(ap_id) for ap_id in ap_set)


def build_representation_fidelity_comparison(
    measured: pd.DataFrame,
    geometry_only: pd.DataFrame,
    wall_context: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare each fixed representation with measured CP3 sensitivity."""
    _, geometry_agreement = compare_sensitivity_rankings(measured, geometry_only)
    _, wall_agreement = compare_sensitivity_rankings(measured, wall_context)
    rows: list[dict] = []
    groups = measured[["scenario", "branch"]].drop_duplicates().sort_values(
        ["scenario", "branch"]
    )
    for item in groups.itertuples(index=False):
        scenario = str(item.scenario)
        branch = str(item.branch)
        measured_top = _highest_sensitivity_ap_set(measured, scenario, branch)
        geometry_top = _highest_sensitivity_ap_set(geometry_only, scenario, branch)
        wall_top = _highest_sensitivity_ap_set(wall_context, scenario, branch)
        geometry_rank = geometry_agreement.loc[
            (geometry_agreement["scenario"] == scenario)
            & (geometry_agreement["branch"] == branch)
        ].iloc[0]
        wall_rank = wall_agreement.loc[
            (wall_agreement["scenario"] == scenario)
            & (wall_agreement["branch"] == branch)
        ].iloc[0]

        geometry_top_defined = measured_top is not None and geometry_top is not None
        wall_top_defined = measured_top is not None and wall_top is not None
        rows.append(
            {
                "scenario": scenario,
                "branch": branch,
                "n_aps_total": int(geometry_rank.n_aps_total),
                "measured_highest_sensitivity_APs": _format_ap_set(measured_top),
                "geometry_only_highest_sensitivity_APs": _format_ap_set(geometry_top),
                "geometry_only_highest_AP_agreement": (
                    measured_top == geometry_top if geometry_top_defined else np.nan
                ),
                "geometry_only_highest_AP_status": (
                    "defined" if geometry_top_defined else "undefined_no_finite_sensitivity"
                ),
                "geometry_only_n_aps_used": int(geometry_rank.n_aps_used),
                "geometry_only_spearman_rho": geometry_rank.spearman_rho,
                "geometry_only_spearman_status": geometry_rank.status,
                "wall_context_highest_sensitivity_APs": _format_ap_set(wall_top),
                "wall_context_highest_AP_agreement": (
                    measured_top == wall_top if wall_top_defined else np.nan
                ),
                "wall_context_highest_AP_status": (
                    "defined" if wall_top_defined else "undefined_no_finite_sensitivity"
                ),
                "wall_context_n_aps_used": int(wall_rank.n_aps_used),
                "wall_context_spearman_rho": wall_rank.spearman_rho,
                "wall_context_spearman_status": wall_rank.status,
            }
        )
    return pd.DataFrame(rows), wall_agreement


def _verify_reused_wall_agreement(recomputed: pd.DataFrame) -> None:
    saved = pd.read_csv(CP3_WALL_AGREEMENT_PATH)
    columns = [
        "scenario",
        "branch",
        "n_aps_total",
        "n_aps_used",
        "spearman_rho",
        "status",
    ]
    pd.testing.assert_frame_equal(
        recomputed[columns].sort_values(["scenario", "branch"]).reset_index(drop=True),
        saved[columns].sort_values(["scenario", "branch"]).reset_index(drop=True),
        check_dtype=False,
        rtol=0.0,
        atol=1e-15,
    )


def _save(frame: pd.DataFrame, name: str) -> Path:
    path = OUTPUT_DIR / name
    frame.to_csv(path, index=False)
    return path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frozen, cp4_config = _load_and_verify_configuration()
    print("[cp4_representation] Verifying prediction link domains...", flush=True)
    cp2_prepared = prepare_cp2_test_data(REFERENCE_REPO)
    cp4_prepared = prepare_cp4_geometry_only_twin(REFERENCE_REPO)
    rss_reference = pd.read_csv(RSS_REFERENCE_PATH)
    inventory = _build_existing_ap_inventory()
    _verify_geometry_ap_domain(
        cp4_prepared.geometry_only_rss,
        cp4_prepared.geometry_only_rtt,
        inventory,
    )

    print("[cp4_representation] Running frozen geometry-only all-AP baseline...", flush=True)
    baseline = run_frozen_positioning(
        source="geometry_only",
        rss_queries=cp4_prepared.geometry_only_rss,
        rtt_queries=cp4_prepared.geometry_only_rtt,
        test_rps=cp2_prepared.test_rps,
        rss_reference=rss_reference,
        frozen=frozen,
    )
    geometry_sensitivity = _run_source_ablations(
        source="geometry_only",
        rss_queries=cp4_prepared.geometry_only_rss,
        rtt_queries=cp4_prepared.geometry_only_rtt,
        test_rps=cp2_prepared.test_rps,
        rss_reference=rss_reference,
        inventory=inventory,
        baseline=baseline,
        frozen=frozen,
    )

    measured = pd.read_csv(CP3_MEASURED_PATH)
    wall_context = pd.read_csv(CP3_WALL_CONTEXT_PATH)
    comparison, wall_agreement = build_representation_fidelity_comparison(
        measured,
        geometry_sensitivity,
        wall_context,
    )
    _verify_reused_wall_agreement(wall_agreement)

    _save(cp4_prepared.link_domain_audit, "prediction_link_domain_audit.csv")
    _save(_geometry_baseline_metrics(baseline), "geometry_only_all_ap_baseline_metrics.csv")
    _save(geometry_sensitivity, "geometry_only_per_ap_sensitivity.csv")
    _save(comparison, "representation_sensitivity_fidelity.csv")

    all_inputs = {
        path.resolve()
        for path in tuple(cp2_prepared.input_paths) + tuple(cp4_prepared.input_paths)
    }
    manifest = {
        "checkpoint": 4,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": "python experiments/run_cp4_geometry_vs_wall_context.py",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "cp4_config_sha256": _sha256(CP4_CONFIG_PATH),
        "protected_inputs": {
            "frozen_cp3_config_sha256": _sha256(CP3_CONFIG_PATH),
            "frozen_cp3_sensitivity_module_sha256": _sha256(
                CP3_SENSITIVITY_MODULE_PATH
            ),
            "frozen_cp3_runner_sha256": _sha256(CP3_RUNNER_PATH),
            "measured_cp3_sensitivity_sha256": _sha256(CP3_MEASURED_PATH),
            "wall_context_cp3_sensitivity_sha256": _sha256(
                CP3_WALL_CONTEXT_PATH
            ),
            "wall_context_cp3_rank_agreement_sha256": _sha256(
                CP3_WALL_AGREEMENT_PATH
            ),
            "geometry_only_prediction_sha256": _sha256(GEOMETRY_PREDICTION_PATH),
            "wall_context_prediction_sha256": _sha256(WALL_PREDICTION_PATH),
        },
        "inputs": [
            {"path": str(path.relative_to(REFERENCE_REPO)), "sha256": _sha256(path)}
            for path in sorted(all_inputs, key=str)
        ],
        "implementation_files": [
            {
                "path": str(path.relative_to(WORKSPACE)),
                "sha256": _sha256(path),
            }
            for path in [
                WORKSPACE / "positioning" / "cp4_data.py",
                WORKSPACE / "experiments" / "run_cp4_geometry_vs_wall_context.py",
                WORKSPACE / "tests" / "test_cp4_geometry_vs_wall_context.py",
            ]
        ],
        "selection_retraining_or_calibration_performed": False,
        "effective_configuration": cp4_config,
    }
    (OUTPUT_DIR / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    _load_and_verify_configuration()
    print(f"[cp4_representation] Saved CP4 outputs to {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
