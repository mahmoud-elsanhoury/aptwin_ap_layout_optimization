# ============================================================
# paper/publication/build_publication_assets.py
# ------------------------------------------------------------
# Purpose:
# - Regenerate the minimum publication figures and tables from frozen results.
# - Preserve a hash-verified source-to-transformation-to-output chain.
#
# Scientific protocol:
# - Read canonical saved results only; do not fit, tune, or select a model.
# - Preserve mixed, negative, failed, tied, and undefined outcomes.
# - Keep held-out test, validation, and later stress evidence visibly distinct.
#
# Outputs:
# - Eight publication figures as vector PDF and 600 dpi PNG.
# - Five publication tables as machine-readable CSV and LaTeX.
# - Compact derived figure data and an asset manifest.
# ============================================================

"""Build deterministic AP-Twin publication assets from canonical evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd


# ============================================================
# Section 1 - Frozen presentation configuration
# ============================================================

SCENARIO_ORDER = [
    "apartment",
    "building",
    "corridor",
    "lecture_theatre",
    "office",
    "office2",
]
SCENARIO_DISPLAY = {
    "apartment": "Apartment",
    "building": "Building",
    "corridor": "Corridor",
    "lecture_theatre": "Lecture Theatre",
    "office": "Office",
    "office2": "Office2",
}
BRANCH_ORDER = ["RSS", "RTT", "HYBRID"]
SEED_SET = [11, 22, 33, 44, 55]
RELOCATION_EXAMPLE_SCENARIOS = [
    "apartment",
    "corridor",
    "lecture_theatre",
]

COLORS = {
    "measured": "#0072B2",
    "twin": "#D55E00",
    "validation": "#56B4E9",
    "official": "#009E73",
    "stress": "#E69F00",
    "neutral": "#666666",
    "undefined": "#E6E6E6",
}

FIGURE_CAPTIONS = {
    "fig01_ap_twin_learning_pipeline": (
        "Six-stage AP-Twin construction and evaluation in the previous AP-Twin study. "
        "Measured environments and AP-RP links provide geometry with measured LOS "
        "inputs, wall, endpoint-context, raster, and graph representations for five "
        "model families. Validation-based early stopping, five fixed seeds, and "
        "macroaveraged RMSE, MAE, and P95 comparisons precede the predicted RSS/RTT "
        "outputs. The legacy row-level analysis is retained for provenance but is not "
        "used in this paper."
    ),
    "fig02_ap_twin_feature_ablation": (
        "Controlled XGBoost feature ablation from the previous AP-Twin study. The "
        "learner, data splits, targets, unweighted fitting, five seeds, and geometry-"
        "level test population are fixed; only the nested feature set changes. The "
        "nine-feature baseline includes two measured LOS inputs. Points show "
        "macroaveraged RMSE mean and sample standard deviation across seeds; lower "
        "values are better."
    ),
    "fig01_decision_validation_workflow": (
        "Evaluation sequence from measured AP-RP data to AP sensitivity and virtual "
        "relocation. The relocation AP, coordinate, models, and comparison rule are "
        "fixed using validation data before relocation outcomes are evaluated on the "
        "held-out test set. Later stress analyses use validation data, and physical "
        "relocation was not measured."
    ),
    "fig02_ap_removal_decision_fidelity": (
        "Agreement between measured and twin AP removal effects on the held-out test "
        "set. Numbers are Spearman correlations within each scenario. A and D mark "
        "agreement and disagreement in the highest-impact set; U marks an undefined "
        "rank."
    ),
    "fig03_relocation_evidence_hierarchy": (
        "Validation, held-out test, and later stress results for the selected virtual "
        "relocations. The residual error event is defined relative to the measured "
        "original layout, whereas the link availability event is defined relative to "
        "twin-origin. Whiskers show sample standard deviation across model seeds or "
        "model combinations."
    ),
    "fig04_link_availability_and_relocation_stress": (
        "Link availability models and their effect on the selected relocations. The "
        "left panel gives log loss macroaveraged across scenarios. The right panel "
        "compares validation RMSE change relative to twin-origin with a fixed observed "
        "link set and with sampled link availability. Negative values favor relocation."
    ),
    "fig05_ap_relocation_examples": (
        "Spatial examples of the frozen virtual relocations that were favorable "
        "relative to both held-out test controls. Gray dots are all candidate locations "
        "evaluated using validation data; blue circles and gold stars show original and "
        "selected AP positions; arrows show relocation. Floorplan geometry is shown in "
        "physical meters. These coordinates are virtual candidates, not verified "
        "mounting sites, and link visibility at the selected coordinates was not "
        "measured."
    ),
    "fig05_ap_relocation_examples_with_other_aps": (
        "Spatial examples of the frozen virtual relocations that were favorable "
        "relative to both held-out test controls. Pale diamonds show the other APs "
        "in each scenario; gray dots are all candidate locations evaluated using "
        "validation data. Blue circles and gold stars show original and selected AP "
        "positions, and arrows show relocation. Floorplan geometry is shown in "
        "physical meters. These coordinates are virtual candidates, not verified "
        "mounting sites, and link visibility at the selected coordinates was not "
        "measured."
    ),
}

TABLE_CAPTIONS = {
    "table00_ap_twin_model_performance": (
        "Geometry-level AP-Twin prediction results from the previous AP-Twin "
        "development study, reproduced here to establish the learned radio model used "
        "in this decision study. Values are macroaveraged across scenarios and reported "
        "as mean $\\pm$ sample standard "
        "deviation across five fixed seeds; lower values are better. RSS is in dB and "
        "RTT is in meters."
    ),
    "table00_training_and_evaluation_protocol": (
        "Model training and propagation scale in the decision study. Counts denote "
        "fixed computational runs or simulations, not independent physical experiments."
    ),
    "table01_data_and_protocol_scope": (
        "Scenario data and evaluation inventory. Candidate coordinates are virtual "
        "locations supported by the RP grid, not verified mounting positions."
    ),
    "table02_ap_decision_fidelity": (
        "Measured and twin AP removal results on the held-out test set. Failure columns "
        "give the number of removals that caused failures for measured and twin inputs; "
        "undefined rank statistics remain unavailable."
    ),
    "table03_relocation_credibility": (
        "Evidence for the selected virtual relocations. Validation, held-out test, and "
        "later modeled stress results are reported separately. Negative RMSE change "
        "favors relocation."
    ),
}


def configure_matplotlib() -> None:
    """Apply a compact, readable, vector-friendly IEEE figure style."""

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.labelsize": 7.5,
            "axes.titlesize": 8.0,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.6,
            "axes.linewidth": 0.7,
            "grid.linewidth": 0.45,
            "lines.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.transparent": False,
        }
    )


# ============================================================
# Section 2 - Canonical-source loading and verification
# ============================================================

def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_source_manifest(path: Path) -> pd.DataFrame:
    """Load and validate the explicit publication-source manifest."""

    manifest = pd.read_csv(path)
    required = {
        "source_key",
        "source_path",
        "sha256",
        "bytes",
        "data_split",
        "publication_role",
    }
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Source manifest is missing columns: {sorted(missing)}")
    if manifest["source_key"].duplicated().any():
        raise ValueError("Source manifest contains duplicate source keys")
    return manifest


def verify_sources(source_root: Path, manifest: pd.DataFrame) -> dict[str, Path]:
    """Resolve every canonical source and reject a missing or changed artifact."""

    resolved: dict[str, Path] = {}
    for row in manifest.itertuples(index=False):
        path = (source_root / row.source_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Required canonical source is missing: {path}")
        actual_bytes = path.stat().st_size
        actual_hash = sha256(path)
        if actual_bytes != int(row.bytes) or actual_hash != row.sha256:
            raise RuntimeError(
                f"Canonical source changed: {row.source_key}; "
                f"bytes={actual_bytes}, sha256={actual_hash}"
            )
        resolved[row.source_key] = path
    return resolved


def require_columns(frame: pd.DataFrame, columns: set[str], source_key: str) -> None:
    """Fail clearly when a canonical artifact no longer matches its frozen schema."""

    missing = columns - set(frame.columns)
    if missing:
        raise ValueError(f"{source_key} is missing columns: {sorted(missing)}")


def read_csv(sources: dict[str, Path], key: str) -> pd.DataFrame:
    """Read a hash-verified CSV source."""

    return pd.read_csv(sources[key])


def read_json(sources: dict[str, Path], key: str) -> dict[str, Any]:
    """Read a hash-verified JSON source."""

    return json.loads(sources[key].read_text(encoding="utf-8"))


def as_bool(value: Any) -> bool | None:
    """Parse canonical boolean fields while preserving unavailable values."""

    if pd.isna(value) or str(value).strip().lower() in {"", "nan", "none"}:
        return None
    lowered = str(value).strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    raise ValueError(f"Unrecognized boolean value: {value!r}")


def display_ap_set(values: pd.Series) -> str:
    """Render an exact AP set without introducing a tie-breaker."""

    numeric = sorted({int(float(value)) for value in values.dropna()})
    return "+".join(str(value) for value in numeric) if numeric else ""


# ============================================================
# Section 3 - Minimal publication datasets
# ============================================================

def build_scope_table(sources: dict[str, Path]) -> pd.DataFrame:
    """Build the scenario/protocol inventory from frozen configuration and results."""

    config = read_json(sources, "cp1_frozen_config")
    cp1 = read_csv(sources, "cp1_validation_metrics")
    cp2 = read_csv(sources, "cp2_positioning_metrics")
    cp3 = read_csv(sources, "cp3_rank_summary")
    protocol = read_json(sources, "cp8_validation_protocol")
    decisions = read_csv(sources, "cp8_validation_decisions")

    require_columns(cp1, {"scope", "scenario", "branch", "n_total"}, "cp1_validation_metrics")
    require_columns(cp2, {"scope", "scenario", "source", "branch", "n_total"}, "cp2_positioning_metrics")
    require_columns(cp3, {"scenario", "branch", "n_aps_total"}, "cp3_rank_summary")
    require_columns(decisions, {"scenario", "validation_decision"}, "cp8_validation_decisions")

    validation = cp1[(cp1["scope"] == "scenario") & (cp1["branch"] == "HYBRID")]
    official = cp2[
        (cp2["scope"] == "scenario")
        & (cp2["source"] == "measured")
        & (cp2["branch"] == "HYBRID")
    ]
    ap_counts = cp3[cp3["branch"] == "HYBRID"]
    candidate_support = protocol["candidate_domain"]["expected_support"]

    rows: list[dict[str, Any]] = []
    for scenario in SCENARIO_ORDER:
        validation_row = validation[validation["scenario"] == scenario].iloc[0]
        official_row = official[official["scenario"] == scenario].iloc[0]
        ap_row = ap_counts[ap_counts["scenario"] == scenario].iloc[0]
        decision_row = decisions[decisions["scenario"] == scenario].iloc[0]
        rows.append(
            {
                "scenario": scenario,
                "scenario_display": SCENARIO_DISPLAY[scenario],
                "n_APs": int(ap_row["n_aps_total"]),
                "scale_m_per_grid_unit": float(
                    config["coordinate_scales_m_per_grid_unit"][scenario]
                ),
                "n_validation_query_RPs": int(validation_row["n_total"]),
                "n_official_test_query_RPs": int(official_row["n_total"]),
                "n_virtual_candidates": int(candidate_support[scenario]["count"]),
                "relocation_decision": str(decision_row["validation_decision"]),
            }
        )
    return pd.DataFrame(rows)


def build_training_protocol_table(sources: dict[str, Path]) -> pd.DataFrame:
    """Build a compact, audited inventory of model fits and propagation runs."""

    cp6 = read_csv(sources, "cp6_training_runs")
    cp8a = read_csv(sources, "cp8a_training_runs")
    cp10 = read_csv(sources, "cp10_training_runs")
    cp11 = read_csv(sources, "cp11_model_metrics")
    propagation = read_csv(sources, "cp11_propagation_combinations")

    for key, frame in [("cp6", cp6), ("cp8a", cp8a), ("cp10", cp10)]:
        require_columns(
            frame,
            {"scenario", "heldout_AP_id", "seed", "status"},
            f"{key}_training_runs",
        )
        if set(frame["status"].astype(str)) != {"complete"}:
            raise RuntimeError(f"{key} includes a non-complete model run")

    expected_seeds = set(SEED_SET)
    for key, frame in [("cp6", cp6), ("cp8a", cp8a), ("cp10", cp10)]:
        seeds = set(pd.to_numeric(frame["seed"], errors="raise").astype(int))
        if seeds != expected_seeds:
            raise RuntimeError(f"{key} seed set changed: {sorted(seeds)}")
        n_aps = len(frame[["scenario", "heldout_AP_id"]].drop_duplicates())
        if n_aps != 34:
            raise RuntimeError(f"{key} held-out AP count changed: {n_aps}")

    require_columns(
        cp11,
        {"scenario", "heldout_AP_id", "component", "seed"},
        "cp11_model_metrics",
    )
    cp11_fits = cp11[pd.to_numeric(cp11["seed"], errors="coerce") >= 0].copy()
    if set(pd.to_numeric(cp11_fits["seed"]).astype(int)) != expected_seeds:
        raise RuntimeError("CP11 fitted-model seed set changed")
    component_counts = cp11_fits.groupby("component").size().to_dict()
    expected_components = {
        "joint_availability": 170,
        "RSS_conditional_magnitude": 170,
        "RTT_conditional_magnitude": 170,
    }
    if component_counts != expected_components:
        raise RuntimeError(f"CP11 fitted-model counts changed: {component_counts}")

    require_columns(
        propagation,
        {
            "scenario",
            "RSS_magnitude_seed",
            "RTT_magnitude_seed",
            "availability_seed",
            "n_fixed_repetitions",
        },
        "cp11_propagation_combinations",
    )
    combinations_per_scenario = propagation.groupby("scenario").size()
    if not (combinations_per_scenario == 125).all():
        raise RuntimeError("CP11 no longer contains 125 model combinations per scenario")
    repetitions = set(pd.to_numeric(propagation["n_fixed_repetitions"]).astype(int))
    if repetitions != {9604}:
        raise RuntimeError(f"CP11 propagation repetition count changed: {repetitions}")

    cp10_counts = cp10.groupby(["representation", "modality"]).size()
    if len(cp10) != 1360 or not (cp10_counts == 170).all():
        raise RuntimeError("CP10 representation/model counts changed")
    if len(cp6) != 340 or len(cp8a) != 340 or len(cp11_fits) != 510:
        raise RuntimeError("A held-out model-fit count changed")

    return pd.DataFrame(
        [
            {
                "stage": "Existing-link analysis",
                "model_or_input": "Wall-context XGBoost",
                "held_out_unit": "None",
                "seeds": "22",
                "scale": "No new fit",
                "data_role": "Saved test-set link predictions",
            },
            {
                "stage": "Held-out AP prediction",
                "model_or_input": "21-feature XGBoost, RSS/RTT",
                "held_out_unit": "1 of 34 APs",
                "seeds": "5",
                "scale": "340 fits",
                "data_role": "Training + early-stopping validation",
            },
            {
                "stage": "Prediction at a new AP coordinate",
                "model_or_input": "19-feature XGBoost, RSS/RTT",
                "held_out_unit": "1 of 34 APs",
                "seeds": "5",
                "scale": "340 fits",
                "data_role": "Training + early-stopping validation",
            },
            {
                "stage": "Link availability ladder",
                "model_or_input": "3 XGBoost inputs + CNN/LAMS",
                "held_out_unit": "1 of 34 APs",
                "seeds": "5",
                "scale": "1,360 fits",
                "data_role": "Training/validation only",
            },
            {
                "stage": "Joint state + magnitudes",
                "model_or_input": "1 classifier + 2 XGBoost regressors",
                "held_out_unit": "1 of 34 APs",
                "seeds": "5",
                "scale": "510 fits",
                "data_role": "Training/validation only",
            },
            {
                "stage": "Link propagation",
                "model_or_input": "Availability $\\times$ RSS $\\times$ RTT",
                "held_out_unit": "Selected AP",
                "seeds": "$5^3$",
                "scale": "125 combinations per scenario; 9,604 draws each",
                "data_role": "Validation stress analysis",
            },
        ]
    )


def build_ap_twin_model_performance_table(
    sources: dict[str, Path],
) -> pd.DataFrame:
    """Extract the verified geometry-level companion-model comparison."""

    source = read_csv(sources, "ap_twin_geometry_model_performance")
    required = {
        "level",
        "target",
        "family",
        "model",
        "n_seeds",
        "seeds",
        "RMSE_macro",
        "RMSE_macro_std",
        "MAE_macro",
        "MAE_macro_std",
        "P95_macro",
        "P95_macro_std",
        "n_total_min",
        "n_total_max",
        "n_scenarios_min",
        "n_scenarios_max",
    }
    require_columns(source, required, "ap_twin_geometry_model_performance")
    expected_families = {
        "CNN_LAMS": ("Hybrid CNN-LAMS", 1),
        "GNN": ("GraphSAGE", 2),
        "MLP": ("Gaussian MLP", 3),
        "RF": ("Random Forest", 4),
        "XGBoost": ("XGB-WallContext", 5),
    }
    selected = source[
        (source["level"] == "geometry")
        & source["family"].isin(expected_families)
        & source["target"].isin(["RSS", "RTT"])
    ].copy()
    if len(selected) != 10:
        raise RuntimeError(
            "Expected ten geometry-level companion model-performance rows"
        )
    if selected.groupby(["target", "family"]).size().ne(1).any():
        raise RuntimeError("Companion model-performance rows are not one-to-one")
    if set(pd.to_numeric(selected["n_seeds"]).astype(int)) != {5}:
        raise RuntimeError("Companion model-performance seed count changed")
    if set(selected["seeds"].astype(str)) != {"11,22,33,44,55"}:
        raise RuntimeError("Companion model-performance seed identities changed")
    if set(pd.to_numeric(selected["n_scenarios_min"]).astype(int)) != {6} or set(
        pd.to_numeric(selected["n_scenarios_max"]).astype(int)
    ) != {6}:
        raise RuntimeError("Companion model-performance scenario count changed")
    if set(pd.to_numeric(selected["n_total_min"]).astype(int)) != {1640, 1641}:
        raise RuntimeError("Companion geometry evaluation populations changed")
    if not np.array_equal(
        pd.to_numeric(selected["n_total_min"]).to_numpy(),
        pd.to_numeric(selected["n_total_max"]).to_numpy(),
    ):
        raise RuntimeError("Geometry population varies across seeds")

    selected["model_display"] = selected["family"].map(
        lambda value: expected_families[value][0]
    )
    selected["model_order"] = selected["family"].map(
        lambda value: expected_families[value][1]
    )
    selected["target_order"] = selected["target"].map({"RSS": 1, "RTT": 2})
    keep = [
        "target",
        "model",
        "model_display",
        "n_seeds",
        "seeds",
        "n_total_min",
        "RMSE_macro",
        "RMSE_macro_std",
        "MAE_macro",
        "MAE_macro_std",
        "P95_macro",
        "P95_macro_std",
        "target_order",
        "model_order",
    ]
    return selected[keep].sort_values(["target_order", "model_order"]).reset_index(
        drop=True
    )


def build_ap_twin_feature_ablation(sources: dict[str, Path]) -> pd.DataFrame:
    """Extract the controlled unweighted XGBoost feature ablation."""

    source = read_csv(sources, "ap_twin_xgb_feature_ladder")
    required = {
        "family",
        "model",
        "level",
        "target",
        "n_seeds",
        "seeds",
        "RMSE_macro_mean",
        "RMSE_macro_std",
    }
    require_columns(source, required, "ap_twin_xgb_feature_ladder")
    expected_models = {
        "XGB_GEOM_ONLY": ("Geometry", 9, 1),
        "XGB_WALL_OBS": ("+ Path obstruction", 13, 2),
        "XGB_WALL_CONTEXT": ("+ Endpoint wall context", 21, 3),
    }
    selected = source[
        (source["family"] == "XGBoost")
        & (source["level"] == "geometry")
        & source["model"].isin(expected_models)
        & source["target"].isin(["RSS", "RTT"])
    ].copy()
    if len(selected) != 6 or selected.groupby(["target", "model"]).size().ne(1).any():
        raise RuntimeError("Expected six controlled geometry-level ablation rows")
    if set(pd.to_numeric(selected["n_seeds"]).astype(int)) != {5} or set(
        selected["seeds"].astype(str)
    ) != {"11,22,33,44,55"}:
        raise RuntimeError("Controlled-ablation seed protocol changed")
    selected["representation"] = selected["model"].map(
        lambda value: expected_models[value][0]
    )
    selected["feature_count"] = selected["model"].map(
        lambda value: expected_models[value][1]
    )
    selected["representation_order"] = selected["model"].map(
        lambda value: expected_models[value][2]
    )
    selected["target_order"] = selected["target"].map({"RSS": 1, "RTT": 2})
    return selected.sort_values(["target_order", "representation_order"]).reset_index(
        drop=True
    )


def build_decision_fidelity_table(sources: dict[str, Path]) -> pd.DataFrame:
    """Combine individual-AP and pair ranking evidence without a composite score."""

    ap_rows = read_csv(sources, "cp3_ap_comparison")
    ap_summary = read_csv(sources, "cp3_rank_summary")
    pair_summary = read_csv(sources, "cp5_pair_rank_summary")

    require_columns(
        ap_rows,
        {
            "scenario",
            "branch",
            "AP_id_raw",
            "measured_ap_rank",
            "twin_ap_rank",
            "n_newly_failed_rps_measured",
            "n_newly_failed_rps_twin",
        },
        "cp3_ap_comparison",
    )
    require_columns(
        ap_summary,
        {"scenario", "branch", "n_aps_total", "n_aps_used", "spearman_rho", "status"},
        "cp3_rank_summary",
    )
    require_columns(
        pair_summary,
        {
            "scenario",
            "branch",
            "n_pairs_total",
            "n_pairs_ranked_full_population",
            "n_failure_causing_pairs_measured",
            "n_failure_causing_pairs_twin",
            "spearman_rho",
            "spearman_status",
            "measured_highest_impact_AP_pairs",
            "twin_highest_impact_AP_pairs",
            "highest_impact_pair_agreement",
            "highest_impact_pair_status",
        },
        "cp5_pair_rank_summary",
    )

    rows: list[dict[str, Any]] = []
    for scenario in SCENARIO_ORDER:
        for branch in BRANCH_ORDER:
            ap_group = ap_rows[
                (ap_rows["scenario"] == scenario) & (ap_rows["branch"] == branch)
            ].copy()
            ap_rank = ap_summary[
                (ap_summary["scenario"] == scenario)
                & (ap_summary["branch"] == branch)
            ].iloc[0]
            pair_rank = pair_summary[
                (pair_summary["scenario"] == scenario)
                & (pair_summary["branch"] == branch)
            ].iloc[0]

            measured_top = display_ap_set(
                ap_group.loc[
                    np.isclose(
                        pd.to_numeric(ap_group["measured_ap_rank"], errors="coerce"),
                        1.0,
                        equal_nan=False,
                    ),
                    "AP_id_raw",
                ]
            )
            twin_top = display_ap_set(
                ap_group.loc[
                    np.isclose(
                        pd.to_numeric(ap_group["twin_ap_rank"], errors="coerce"),
                        1.0,
                        equal_nan=False,
                    ),
                    "AP_id_raw",
                ]
            )
            ap_top_status = "defined" if measured_top and twin_top else "undefined"
            ap_top_agreement = (
                measured_top == twin_top if ap_top_status == "defined" else None
            )

            rows.append(
                {
                    "scenario": scenario,
                    "scenario_display": SCENARIO_DISPLAY[scenario],
                    "branch": branch,
                    "individual_spearman_rho": pd.to_numeric(
                        ap_rank["spearman_rho"], errors="coerce"
                    ),
                    "individual_spearman_status": str(ap_rank["status"]),
                    "individual_top_measured": measured_top,
                    "individual_top_twin": twin_top,
                    "individual_top_agreement": ap_top_agreement,
                    "individual_top_status": ap_top_status,
                    "individual_failure_APs_measured": int(
                        (pd.to_numeric(ap_group["n_newly_failed_rps_measured"], errors="coerce") > 0).sum()
                    ),
                    "individual_failure_APs_twin": int(
                        (pd.to_numeric(ap_group["n_newly_failed_rps_twin"], errors="coerce") > 0).sum()
                    ),
                    "individual_APs_used": int(ap_rank["n_aps_used"]),
                    "individual_APs_total": int(ap_rank["n_aps_total"]),
                    "pair_spearman_rho": pd.to_numeric(
                        pair_rank["spearman_rho"], errors="coerce"
                    ),
                    "pair_spearman_status": str(pair_rank["spearman_status"]),
                    "pair_top_measured": str(pair_rank["measured_highest_impact_AP_pairs"]),
                    "pair_top_twin": str(pair_rank["twin_highest_impact_AP_pairs"]),
                    "pair_top_agreement": as_bool(pair_rank["highest_impact_pair_agreement"]),
                    "pair_top_status": str(pair_rank["highest_impact_pair_status"]),
                    "pair_failure_pairs_measured": int(
                        pair_rank["n_failure_causing_pairs_measured"]
                    ),
                    "pair_failure_pairs_twin": int(
                        pair_rank["n_failure_causing_pairs_twin"]
                    ),
                    "pairs_ranked": int(pair_rank["n_pairs_ranked_full_population"]),
                    "pairs_total": int(pair_rank["n_pairs_total"]),
                }
            )
    return pd.DataFrame(rows)


def _comparison_value(
    official: pd.DataFrame,
    scenario: str,
    comparison: str,
    column: str,
) -> float:
    selected = official[
        (official["scenario"] == scenario) & (official["comparison"] == comparison)
    ]
    if len(selected) != 1:
        raise RuntimeError(
            f"Expected one official comparison row for {scenario}/{comparison}"
        )
    return float(selected.iloc[0][column])


def build_relocation_table(sources: dict[str, Path]) -> pd.DataFrame:
    """Assemble the validation, official, and stress evidence without merging tiers."""

    config = read_json(sources, "cp1_frozen_config")
    protocol = read_json(sources, "cp8_validation_protocol")
    decisions = read_csv(sources, "cp8_validation_decisions")
    candidates = read_csv(sources, "cp8_candidate_per_seed")
    controls = read_csv(sources, "cp8_control_per_seed")
    robustness = read_csv(sources, "cp8_robustness_summary")
    official = read_csv(sources, "cp8_official_comparisons")
    official_metrics = read_csv(sources, "cp8_official_metrics")
    link_aware = read_csv(sources, "cp11_propagation_summary")

    official = official[
        official["scenario"].isin(SCENARIO_ORDER) & (official["scenario"] != "office")
    ].copy()
    original_by_scenario = {
        row["scenario"]: row for row in protocol["AP_selection"]
    }

    rows: list[dict[str, Any]] = []
    for scenario in SCENARIO_ORDER:
        decision = decisions[decisions["scenario"] == scenario].iloc[0]
        source_ap = original_by_scenario[scenario]
        scale = float(config["coordinate_scales_m_per_grid_unit"][scenario])
        if decision["validation_decision"] != "validation_selected_virtual_relocation":
            rows.append(
                {
                    "scenario": scenario,
                    "scenario_display": SCENARIO_DISPLAY[scenario],
                    "decision_status": str(decision["validation_decision"]),
                    "selected_AP_id": np.nan,
                    "original_x_m": np.nan,
                    "original_y_m": np.nan,
                    "relocated_x_m": np.nan,
                    "relocated_y_m": np.nan,
                }
            )
            continue

        candidate_id = str(decision["selected_candidate_id"])
        selected_candidates = candidates[
            (candidates["scenario"] == scenario)
            & (candidates["candidate_id"] == candidate_id)
            & (candidates["status"] == "defined")
        ][["seed", "RMSE_m"]].copy()
        twin_origin = controls[
            (controls["scenario"] == scenario)
            & (controls["control"] == "twin_origin")
            & (controls["status"] == "defined")
        ][["seed", "RMSE_m"]].copy()
        selected_candidates["seed"] = pd.to_numeric(selected_candidates["seed"])
        twin_origin["seed"] = pd.to_numeric(twin_origin["seed"])
        paired = selected_candidates.merge(
            twin_origin,
            on="seed",
            suffixes=("_candidate", "_origin"),
            validate="one_to_one",
        )
        if sorted(paired["seed"].astype(int).tolist()) != SEED_SET:
            raise RuntimeError(f"Incomplete validation seed pairing for {scenario}")
        paired["delta_RMSE_m"] = paired["RMSE_m_candidate"] - paired["RMSE_m_origin"]

        robust = robustness[robustness["scenario"] == scenario].iloc[0]
        link = link_aware[link_aware["scenario"] == scenario].iloc[0]
        metrics = official_metrics[official_metrics["scenario"] == scenario]
        failure_by_condition = metrics.set_index("condition")[
            "n_failed_full_test_RPs_mean"
        ].apply(pd.to_numeric, errors="coerce")
        failure_mean = pd.to_numeric(
            metrics["n_failed_full_test_RPs_mean"], errors="coerce"
        ).max()

        rows.append(
            {
                "scenario": scenario,
                "scenario_display": SCENARIO_DISPLAY[scenario],
                "decision_status": str(decision["validation_decision"]),
                "selected_AP_id": int(float(decision["selected_AP_id"])),
                "original_x_m": float(source_ap["original_AP_x_grid"]) * scale,
                "original_y_m": float(source_ap["original_AP_y_grid"]) * scale,
                "relocated_x_m": float(decision["selected_candidate_x_m"]),
                "relocated_y_m": float(decision["selected_candidate_y_m"]),
                "validation_delta_vs_twin_origin_RMSE_m_mean": float(
                    paired["delta_RMSE_m"].mean()
                ),
                "validation_delta_vs_twin_origin_RMSE_m_std": float(
                    paired["delta_RMSE_m"].std(ddof=1)
                ),
                "official_twin_origin_minus_measured_RMSE_m_mean": _comparison_value(
                    official,
                    scenario,
                    "twin_origin_minus_measured_original",
                    "delta_RMSE_m_mean",
                ),
                "official_twin_origin_minus_measured_RMSE_m_std": _comparison_value(
                    official,
                    scenario,
                    "twin_origin_minus_measured_original",
                    "delta_RMSE_m_sample_std",
                ),
                "official_relocation_minus_measured_RMSE_m_mean": _comparison_value(
                    official,
                    scenario,
                    "frozen_relocation_minus_measured_original",
                    "delta_RMSE_m_mean",
                ),
                "official_relocation_minus_measured_RMSE_m_std": _comparison_value(
                    official,
                    scenario,
                    "frozen_relocation_minus_measured_original",
                    "delta_RMSE_m_sample_std",
                ),
                "official_relocation_minus_twin_origin_RMSE_m_mean": _comparison_value(
                    official,
                    scenario,
                    "frozen_relocation_minus_twin_origin",
                    "delta_RMSE_m_mean",
                ),
                "official_relocation_minus_twin_origin_RMSE_m_std": _comparison_value(
                    official,
                    scenario,
                    "frozen_relocation_minus_twin_origin",
                    "delta_RMSE_m_sample_std",
                ),
                "official_failed_RPs_mean_max_across_model_conditions": float(failure_mean),
                "official_twin_origin_failed_RPs_mean": float(
                    failure_by_condition.loc["twin_origin"]
                ),
                "official_relocation_failed_RPs_mean": float(
                    failure_by_condition.loc["frozen_relocation"]
                ),
                "residual_robustness_frequency_mean": float(
                    robust["primary_robustness_frequency_mean_across_seeds"]
                ),
                "residual_robustness_frequency_std": float(
                    robust["primary_robustness_frequency_sample_std_across_seeds"]
                ),
                "link_aware_primary_frequency_mean": float(
                    link["primary_event_frequency_mean_across_combinations"]
                ),
                "link_aware_primary_frequency_std": float(
                    link["primary_event_frequency_sample_std_across_combinations"]
                ),
                "link_aware_delta_vs_twin_origin_RMSE_m_mean": float(
                    link["relocation_minus_origin_RMSE_mean_mean_across_combinations"]
                ),
                "link_aware_delta_vs_twin_origin_RMSE_m_std": float(
                    link["relocation_minus_origin_RMSE_mean_sample_std_across_combinations"]
                ),
                "link_aware_origin_success_frequency_mean": float(
                    link["twin_origin_complete_population_success_frequency_mean_across_combinations"]
                ),
                "link_aware_relocation_success_frequency_mean": float(
                    link["relocation_complete_population_success_frequency_mean_across_combinations"]
                ),
                "n_link_aware_model_combinations": int(link["n_model_combinations"]),
            }
        )
    return pd.DataFrame(rows)


def build_relocation_example_data(sources: dict[str, Path]) -> pd.DataFrame:
    """Assemble frozen candidate coordinates for the selected spatial examples."""

    candidates = read_csv(sources, "cp8_candidate_inventory")
    decisions = read_csv(sources, "cp8_validation_decisions")
    protocol = read_json(sources, "cp8_validation_protocol")
    official = read_csv(sources, "cp8_official_comparisons")

    require_columns(
        candidates,
        {
            "scenario",
            "candidate_id",
            "candidate_x_grid",
            "candidate_y_grid",
            "candidate_x_m",
            "candidate_y_m",
            "scale_m_per_grid_unit",
            "candidate_evaluation_authorized",
        },
        "cp8_candidate_inventory",
    )
    require_columns(
        decisions,
        {
            "scenario",
            "selected_AP_id",
            "validation_decision",
            "selected_candidate_id",
            "selected_candidate_x_m",
            "selected_candidate_y_m",
        },
        "cp8_validation_decisions",
    )
    require_columns(
        official,
        {"scenario", "comparison", "delta_RMSE_m_mean"},
        "cp8_official_comparisons",
    )

    selected_ap = {row["scenario"]: row for row in protocol["AP_selection"]}
    expected_support = protocol["candidate_domain"]["expected_support"]
    rows: list[pd.DataFrame] = []
    for scenario in RELOCATION_EXAMPLE_SCENARIOS:
        scenario_candidates = candidates[candidates["scenario"] == scenario].copy()
        if scenario_candidates.empty:
            raise RuntimeError(f"No frozen relocation candidates for {scenario}")
        authorized = scenario_candidates["candidate_evaluation_authorized"].map(as_bool)
        if not authorized.eq(True).all():
            raise RuntimeError(f"Unauthorized candidate found in the {scenario} inventory")
        if scenario_candidates["candidate_id"].duplicated().any():
            raise RuntimeError(f"Duplicate candidate IDs found for {scenario}")

        expected_count = int(expected_support[scenario]["count"])
        if len(scenario_candidates) != expected_count:
            raise RuntimeError(
                f"Candidate count changed for {scenario}: "
                f"{len(scenario_candidates)} != {expected_count}"
            )

        decision = decisions[decisions["scenario"] == scenario]
        if len(decision) != 1:
            raise RuntimeError(f"Expected one frozen relocation decision for {scenario}")
        decision = decision.iloc[0]
        if decision["validation_decision"] != "validation_selected_virtual_relocation":
            raise RuntimeError(f"No frozen relocation is available for {scenario}")

        selected_id = str(decision["selected_candidate_id"])
        selected_row = scenario_candidates[
            scenario_candidates["candidate_id"] == selected_id
        ]
        if len(selected_row) != 1:
            raise RuntimeError(f"Selected candidate is not unique for {scenario}")
        selected_row = selected_row.iloc[0]
        if not np.isclose(
            float(selected_row["candidate_x_m"]),
            float(decision["selected_candidate_x_m"]),
        ) or not np.isclose(
            float(selected_row["candidate_y_m"]),
            float(decision["selected_candidate_y_m"]),
        ):
            raise RuntimeError(f"Selected candidate coordinates disagree for {scenario}")

        scale_values = pd.to_numeric(
            scenario_candidates["scale_m_per_grid_unit"], errors="raise"
        ).unique()
        if len(scale_values) != 1:
            raise RuntimeError(f"Candidate scale is not unique for {scenario}")
        scale = float(scale_values[0])
        ap = selected_ap[scenario]
        if ap["status"] != "selected_unique_measured_validation_minimum":
            raise RuntimeError(f"Selected AP status changed for {scenario}")

        versus_measured = _comparison_value(
            official,
            scenario,
            "frozen_relocation_minus_measured_original",
            "delta_RMSE_m_mean",
        )
        versus_twin_origin = _comparison_value(
            official,
            scenario,
            "frozen_relocation_minus_twin_origin",
            "delta_RMSE_m_mean",
        )
        if not (versus_measured < 0.0 and versus_twin_origin < 0.0):
            raise RuntimeError(
                f"The favorable-both-controls label is unsupported for {scenario}"
            )

        scenario_candidates["scenario_display"] = SCENARIO_DISPLAY[scenario]
        scenario_candidates["selected_AP_id"] = int(float(decision["selected_AP_id"]))
        scenario_candidates["is_selected_candidate"] = (
            scenario_candidates["candidate_id"] == selected_id
        )
        scenario_candidates["original_x_m"] = float(ap["original_AP_x_grid"]) * scale
        scenario_candidates["original_y_m"] = float(ap["original_AP_y_grid"]) * scale
        scenario_candidates["selected_x_m"] = float(decision["selected_candidate_x_m"])
        scenario_candidates["selected_y_m"] = float(decision["selected_candidate_y_m"])
        scenario_candidates["n_candidates"] = expected_count
        scenario_candidates["heldout_test_delta_vs_measured_m"] = versus_measured
        scenario_candidates["heldout_test_delta_vs_twin_origin_m"] = versus_twin_origin
        scenario_candidates["outcome_note"] = (
            "Held-out test: favorable relative to both controls"
        )
        rows.append(scenario_candidates)

    return pd.concat(rows, ignore_index=True)


def build_relocation_other_ap_data(
    sources: dict[str, Path],
    relocation_examples: pd.DataFrame,
) -> pd.DataFrame:
    """Load authoritative non-focal AP coordinates for the relocation panels."""

    ap_coordinates = read_csv(sources, "publication_ap_coordinates")
    require_columns(
        ap_coordinates,
        {
            "scenario",
            "AP_id_raw",
            "AP_x_grid",
            "AP_y_grid",
            "scale_m_per_grid_unit",
            "AP_x_m",
            "AP_y_m",
            "authoritative_source_key",
            "authoritative_source_path",
        },
        "publication_ap_coordinates",
    )
    if set(ap_coordinates["scenario"]) != set(RELOCATION_EXAMPLE_SCENARIOS):
        raise RuntimeError("Publication AP-coordinate scenario inventory changed")
    if ap_coordinates.duplicated(["scenario", "AP_id_raw"]).any():
        raise RuntimeError("Duplicate scenario/AP identities in publication AP coordinates")

    rows: list[pd.DataFrame] = []
    for scenario in RELOCATION_EXAMPLE_SCENARIOS:
        scenario_aps = ap_coordinates[ap_coordinates["scenario"] == scenario].copy()
        scenario_examples = relocation_examples[
            relocation_examples["scenario"] == scenario
        ]
        if scenario_examples.empty:
            raise RuntimeError(f"No relocation example data for {scenario}")
        example = scenario_examples.iloc[0]
        focal_ap = int(example["selected_AP_id"])
        scenario_aps["AP_id_raw"] = pd.to_numeric(
            scenario_aps["AP_id_raw"], errors="raise"
        ).astype(int)
        if (scenario_aps["AP_id_raw"] == focal_ap).sum() != 1:
            raise RuntimeError(f"Focal AP{focal_ap} is not unique in {scenario}")

        for column in [
            "AP_x_grid",
            "AP_y_grid",
            "scale_m_per_grid_unit",
            "AP_x_m",
            "AP_y_m",
        ]:
            scenario_aps[column] = pd.to_numeric(scenario_aps[column], errors="raise")
        if not np.allclose(
            scenario_aps["AP_x_grid"] * scenario_aps["scale_m_per_grid_unit"],
            scenario_aps["AP_x_m"],
        ) or not np.allclose(
            scenario_aps["AP_y_grid"] * scenario_aps["scale_m_per_grid_unit"],
            scenario_aps["AP_y_m"],
        ):
            raise RuntimeError(f"AP coordinate conversion changed for {scenario}")

        focal = scenario_aps[scenario_aps["AP_id_raw"] == focal_ap].iloc[0]
        if not np.isclose(float(focal["AP_x_m"]), float(example["original_x_m"])) or not np.isclose(
            float(focal["AP_y_m"]), float(example["original_y_m"])
        ):
            raise RuntimeError(f"Focal AP coordinates disagree for {scenario}")

        other_aps = scenario_aps[scenario_aps["AP_id_raw"] != focal_ap].copy()
        if other_aps.empty:
            raise RuntimeError(f"No non-focal APs are available for {scenario}")
        other_aps["focal_AP_id"] = focal_ap
        rows.append(other_aps)

    return pd.concat(rows, ignore_index=True)


# ============================================================
# Section 4 - Publication figures
# ============================================================

def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    """Save deterministic vector and high-resolution raster versions."""

    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"{stem}.pdf"
    png_path = output_dir / f"{stem}.png"
    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        metadata={
            "Title": stem,
            "Creator": "AP-Twin publication builder",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    fig.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
        metadata={"Title": stem, "Software": "AP-Twin publication builder"},
    )
    plt.close(fig)
    return [pdf_path, png_path]


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    facecolor: str,
    linestyle: str = "-",
) -> None:
    """Draw one compact workflow node."""

    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        linewidth=0.8,
        edgecolor="#444444",
        facecolor=facecolor,
        linestyle=linestyle,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=7.0,
        linespacing=1.05,
    )


def connect(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
) -> None:
    """Connect workflow nodes with a restrained directional arrow."""

    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.8},
    )


def _draw_floorplan_thumbnail(
    ax: plt.Axes,
    floorplan: dict[str, Any],
    bounds: tuple[float, float, float, float],
    label: str,
) -> None:
    """Render one verified vector floorplan inside an axes-coordinate box."""

    x, y, width, height = bounds
    outer = floorplan["outer_box"]
    x_min, x_max = float(outer["x_min"]), float(outer["x_max"])
    y_min, y_max = float(outer["y_min"]), float(outer["y_max"])
    span_x = max(x_max - x_min, 1e-9)
    span_y = max(y_max - y_min, 1e-9)

    def map_point(x_value: float, y_value: float) -> tuple[float, float]:
        return (
            x + (float(x_value) - x_min) / span_x * width,
            y + (float(y_value) - y_min) / span_y * height,
        )

    for wall in floorplan["walls"]:
        wall_type = wall["type"]
        if wall_type == "h":
            p0 = map_point(wall["x0"], wall["y"])
            p1 = map_point(wall["x1"], wall["y"])
        elif wall_type == "v":
            p0 = map_point(wall["x"], wall["y0"])
            p1 = map_point(wall["x"], wall["y1"])
        elif wall_type == "segment":
            p0 = map_point(wall["x0"], wall["y0"])
            p1 = map_point(wall["x1"], wall["y1"])
        else:
            raise ValueError(f"Unsupported wall type in publication floorplan: {wall_type}")
        color = "#303030" if wall.get("role") == "external" else "#9A9A9A"
        linewidth = 0.48 if wall.get("role") == "external" else 0.28
        ax.plot(
            [p0[0], p1[0]],
            [p0[1], p1[1]],
            color=color,
            linewidth=linewidth,
            solid_capstyle="round",
            clip_on=True,
        )
    ax.text(x + width / 2, y - 0.012, label, ha="center", va="top", fontsize=3.8)


def plot_ap_twin_learning_pipeline(
    pipeline_spec: pd.DataFrame,
    floorplans: dict[str, Any],
    output_dir: Path,
) -> list[Path]:
    """Redraw the author's six-stage AP-Twin pipeline without changing its logic."""

    require_columns(
        pipeline_spec,
        {"stage_order", "stage_name", "stage_content"},
        "ap_twin_pipeline_spec",
    )
    expected_stages = [
        "Measured environments",
        "AP-link data",
        "Features",
        "Models",
        "Evaluation",
        "Outputs and uses",
    ]
    ordered = pipeline_spec.sort_values("stage_order")
    if ordered["stage_name"].tolist() != expected_stages:
        raise RuntimeError("The author-verified six-stage AP-Twin specification changed")
    if set(floorplans) != set(SCENARIO_ORDER):
        raise RuntimeError("The vector floorplan inventory no longer contains six scenarios")

    fig, ax = plt.subplots(figsize=(7.16, 5.35))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    stage_rows = [
        (0.012, 0.842, 0.976, 0.135, "#F4F8FD", "#4C78A8"),
        (0.012, 0.695, 0.976, 0.120, "#F3FAF1", "#59A14F"),
        (0.012, 0.535, 0.976, 0.133, "#FFF8EC", "#E69F00"),
        (0.012, 0.397, 0.976, 0.112, "#F7F3FC", "#8064A2"),
        (0.012, 0.215, 0.976, 0.155, "#F4F8FD", "#4C78A8"),
        (0.012, 0.020, 0.976, 0.167, "#F0FAFA", "#2A8C8C"),
    ]
    for index, (x, y, width, height, face, accent) in enumerate(stage_rows, start=1):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0.005,rounding_size=0.010",
                facecolor=face,
                edgecolor=accent,
                linewidth=0.85,
            )
        )
        badge_x = x + 0.023
        badge_y = y + height / 2
        ax.add_patch(plt.Circle((badge_x, badge_y), 0.014, color=accent))
        ax.text(
            badge_x,
            badge_y,
            str(index),
            color="white",
            ha="center",
            va="center",
            fontsize=5.7,
            fontweight="bold",
        )
        ax.text(
            x + 0.050,
            badge_y,
            expected_stages[index - 1].replace(" ", "\n", 1),
            ha="left",
            va="center",
            fontsize=6.1,
            fontweight="bold",
            linespacing=0.95,
        )
        if index < len(stage_rows):
            next_y = stage_rows[index][1] + stage_rows[index][3]
            connect(ax, (0.50, y - 0.003), (0.50, next_y + 0.003))

    content_x = 0.155

    # Stage 1 - the six measured environments and AP/RP coordinate context.
    _, y, _, height, _, accent = stage_rows[0]
    plan_order = [
        ("apartment", "Apartment"),
        ("building", "Building"),
        ("corridor", "Corridor"),
        ("lecture_theatre", "Theatre"),
        ("office", "Office"),
        ("office2", "Office2"),
    ]
    for plan_index, (scenario, label) in enumerate(plan_order):
        cell_x = content_x + plan_index * 0.119
        _draw_floorplan_thumbnail(
            ax,
            floorplans[scenario],
            (cell_x, y + 0.040, 0.086, height - 0.058),
            label,
        )
    ax.add_patch(
        FancyBboxPatch(
            (0.882, y + 0.035),
            0.080,
            0.073,
            boxstyle="round,pad=0.003",
            facecolor="white",
            edgecolor=accent,
            linewidth=0.5,
        )
    )
    ax.plot(0.902, y + 0.079, marker="s", markersize=4.0, color="#4C78A8")
    ax.plot(0.902, y + 0.053, marker="o", markersize=4.0, color="#59A14F")
    ax.text(0.916, y + 0.079, "AP", va="center", fontsize=5.2)
    ax.text(0.916, y + 0.053, "RP", va="center", fontsize=5.2)

    # Stage 2 - one AP linked to RP-specific RSS and RTT observations.
    _, y, _, height, _, accent = stage_rows[1]
    ap_x, ap_y = 0.240, y + height / 2
    ax.add_patch(
        FancyBboxPatch(
            (ap_x - 0.018, ap_y - 0.017),
            0.036,
            0.034,
            boxstyle="round,pad=0.003",
            facecolor="#4C78A8",
            edgecolor="#244B73",
            linewidth=0.6,
        )
    )
    ax.text(ap_x, ap_y - 0.030, "AP $(x_i,y_i)$", ha="center", va="top", fontsize=5.2)
    for link_index, rp_y in enumerate([y + 0.030, y + 0.061, y + 0.092], start=1):
        rp_x = 0.425
        ax.plot([ap_x + 0.020, rp_x - 0.008], [ap_y, rp_y], "--", color=accent, linewidth=0.65)
        ax.plot(rp_x, rp_y, marker="o", color=accent, markersize=3.5)
        ax.text(
            0.455,
            rp_y,
            rf"$RSS_{{i{link_index}}},\ RTT_{{i{link_index}}}$",
            va="center",
            fontsize=5.6,
        )
    ax.text(0.916, y + 0.078, "RSS", ha="center", fontsize=5.4, fontweight="bold", color="#2F6FAD")
    for bar_index, bar_height in enumerate([0.012, 0.021, 0.031, 0.043]):
        ax.add_patch(plt.Rectangle((0.892 + bar_index * 0.011, y + 0.033), 0.007, bar_height, color="#2F6FAD"))
    ax.add_patch(plt.Circle((0.916, y + 0.030), 0.012, fill=False, edgecolor="#2F6FAD", linewidth=0.8))
    ax.plot([0.916, 0.922], [y + 0.030, y + 0.038], color="#2F6FAD", linewidth=0.8)
    ax.text(0.945, y + 0.030, "RTT", va="center", fontsize=5.4, fontweight="bold", color="#2F6FAD")

    # Stage 3 - the author's geometry, wall, and context grouping plus learned inputs.
    _, y, _, height, _, accent = stage_rows[2]
    feature_groups = [
        (0.165, "Geometry + measured LOS", "AP/RP coordinates\n$\\Delta x,\\Delta y$, distance\nLOS_flag, LOS_known"),
        (0.325, "Walls", "Path crossings\ninternal/external\nobstruction counts"),
        (0.485, "Endpoint context", "Nearest-wall distances\nand near-wall indicators"),
        (0.645, "LAMS raster", "Floorplan image\naround the AP-RP link"),
        (0.805, "AP-RP graph", "Link geometry\nas graph structure"),
    ]
    for group_x, title, detail in feature_groups:
        ax.add_patch(
            FancyBboxPatch(
                (group_x, y + 0.025),
                0.145,
                height - 0.050,
                boxstyle="round,pad=0.004",
                facecolor="white",
                edgecolor=accent,
                linewidth=0.55,
            )
        )
        ax.text(group_x + 0.0725, y + height - 0.034, title, ha="center", va="center", fontsize=5.45, fontweight="bold")
        ax.text(group_x + 0.0725, y + 0.046, detail, ha="center", va="center", fontsize=4.55, linespacing=1.03)

    # Stage 4 - all five machine-learning/deep-learning families in the source figure.
    _, y, _, height, _, accent = stage_rows[3]
    model_labels = ["Gaussian MLP", "XGBoost", "Random Forest", "GraphSAGE", "CNN-LAMS"]
    for model_index, label in enumerate(model_labels):
        model_x = content_x + model_index * 0.162
        ax.add_patch(
            FancyBboxPatch(
                (model_x, y + 0.026),
                0.142,
                height - 0.052,
                boxstyle="round,pad=0.004",
                facecolor="white",
                edgecolor=accent,
                linewidth=0.55,
            )
        )
        icon_y = y + height - 0.040
        node_x = [model_x + 0.042, model_x + 0.071, model_x + 0.100]
        ax.plot(node_x, [icon_y, icon_y - 0.016, icon_y], color=accent, linewidth=0.45)
        ax.plot(node_x, [icon_y, icon_y - 0.016, icon_y], "o", color=accent, markersize=2.2)
        ax.text(model_x + 0.071, y + 0.038, label, ha="center", va="center", fontsize=5.3, fontweight="bold")

    # Stage 5 - retain both evaluation levels and the complete metric/training controls.
    _, y, _, height, _, accent = stage_rows[4]
    evaluation_panels = [
        ("Geometry-level error", False),
        ("Legacy row-level analysis\nnot used here", True),
    ]
    for panel_index, (title, is_legacy) in enumerate(evaluation_panels):
        panel_x = content_x + panel_index * 0.285
        panel_w = 0.260
        ax.add_patch(
            FancyBboxPatch(
                (panel_x, y + 0.024),
                panel_w,
                height - 0.048,
                boxstyle="round,pad=0.003",
                facecolor="#F0F0F0" if is_legacy else "white",
                edgecolor="#9A9A9A" if is_legacy else accent,
                linewidth=0.55,
            )
        )
        ax.text(
            panel_x + panel_w / 2,
            y + height - 0.031,
            title,
            ha="center",
            va="center",
            fontsize=5.0 if is_legacy else 5.6,
            fontweight="bold",
            color="#666666" if is_legacy else "black",
            linespacing=0.95,
        )
        x_curve = np.linspace(panel_x + 0.030, panel_x + 0.160, 60)
        for curve_index, color in enumerate(["#4C78A8", "#59A14F", "#E69F00"]):
            rate = 18.0 - curve_index * 4.0 - panel_index * 1.5
            scaled = (x_curve - x_curve.min()) / max(np.ptp(x_curve), 1e-9)
            y_curve = y + 0.045 + (height - 0.096) * (1.0 - np.exp(-rate * scaled))
            ax.plot(
                x_curve,
                y_curve,
                color="#9A9A9A" if is_legacy else color,
                linewidth=0.8,
                alpha=0.75 if is_legacy else 1.0,
            )
        ax.plot([panel_x + 0.027, panel_x + 0.027], [y + 0.044, y + height - 0.049], color="#555555", linewidth=0.45)
        ax.plot([panel_x + 0.027, panel_x + 0.170], [y + 0.044, y + 0.044], color="#555555", linewidth=0.45)
        ax.text(panel_x + 0.100, y + 0.047, "absolute error", ha="center", va="bottom", fontsize=4.2)
        ax.text(panel_x + 0.205, y + 0.085, "CDF", ha="center", va="center", fontsize=5.1)
    controls = [
        "RMSE  |  MAE  |  P95",
        "Validation-based early stopping",
        "Five fixed model seeds",
        "Macroaverage across scenarios",
    ]
    for item_index, item in enumerate(controls):
        ax.text(0.748, y + height - 0.034 - item_index * 0.030, item, ha="left", va="center", fontsize=5.35, fontweight="bold" if item_index == 0 else "normal")

    # Stage 6 - distinguish model outputs from potential downstream uses.
    _, y, _, height, _, accent = stage_rows[5]
    map_x, map_y, map_w, map_h = content_x, y + 0.035, 0.205, height - 0.078
    for grid_y in range(4):
        for grid_x in range(7):
            value = (grid_x + grid_y) / 9.0
            ax.add_patch(
                plt.Rectangle(
                    (map_x + grid_x * map_w / 7, map_y + grid_y * map_h / 4),
                    map_w / 7,
                    map_h / 4,
                    facecolor=plt.cm.viridis(value),
                    edgecolor="none",
                )
            )
    ax.add_patch(plt.Rectangle((map_x, map_y), map_w, map_h, fill=False, edgecolor=accent, linewidth=0.6))
    ax.plot(map_x + 0.055, map_y + 0.032, marker="s", color="#234F7D", markersize=4.0)
    ax.plot(map_x + 0.145, map_y + 0.070, marker="o", color="#F2F2F2", markeredgecolor="#333333", markersize=3.2)
    ax.text(map_x + map_w / 2, y + height - 0.022, "Predicted RSS / RTT", ha="center", va="center", fontsize=5.6, fontweight="bold")
    ax.text(map_x + map_w + 0.010, map_y + map_h - 0.005, "High", fontsize=4.5, va="top")
    ax.text(map_x + map_w + 0.010, map_y + 0.005, "Low", fontsize=4.5, va="bottom")

    ax.text(
        0.690,
        y + height - 0.022,
        "Potential downstream uses",
        ha="center",
        va="center",
        fontsize=5.6,
        fontweight="bold",
    )
    action_items = [
        ("Add AP", "+", "#009E73"),
        ("Move AP", r"$\rightarrow$", "#0072B2"),
        ("Remove AP", r"$-$", "#D55E00"),
    ]
    for action_index, (label, symbol, color) in enumerate(action_items):
        action_x = 0.435 + action_index * 0.175
        ax.add_patch(
            FancyBboxPatch(
                (action_x, y + 0.043),
                0.155,
                height - 0.075,
                boxstyle="round,pad=0.004",
                facecolor="white",
                edgecolor=accent,
                linewidth=0.55,
            )
        )
        ax.text(action_x + 0.0775, y + height - 0.046, label, ha="center", va="center", fontsize=5.5, fontweight="bold", color=color)
        ax.add_patch(plt.Circle((action_x + 0.0775, y + 0.080), 0.017, color=color))
        ax.text(action_x + 0.0775, y + 0.080, symbol, color="white", ha="center", va="center", fontsize=7.0, fontweight="bold")
    ax.text(
        0.690,
        y + 0.025,
        "Illustrative AP changes  |  positioning analysis",
        ha="center",
        va="center",
        fontsize=5.2,
        color="#333333",
    )

    return save_figure(fig, output_dir, "fig01_ap_twin_learning_pipeline")


def plot_ap_twin_feature_ablation(
    data: pd.DataFrame,
    output_dir: Path,
) -> list[Path]:
    """Plot the controlled companion XGBoost feature ablation."""

    require_columns(
        data,
        {
            "target",
            "representation",
            "representation_order",
            "RMSE_macro_mean",
            "RMSE_macro_std",
        },
        "ap_twin_feature_ablation",
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.35), constrained_layout=True)
    labels = ["Geometry +\nmeasured LOS", "+ Path\nobstruction", "+ Endpoint\nwall context"]
    for ax, target, unit, color in zip(
        axes,
        ["RSS", "RTT"],
        ["dB", "m"],
        ["#0072B2", "#D55E00"],
        strict=True,
    ):
        subset = data[data["target"] == target].sort_values(
            "representation_order"
        )
        if len(subset) != 3:
            raise RuntimeError(f"Incomplete {target} feature ablation")
        means = pd.to_numeric(subset["RMSE_macro_mean"]).to_numpy()
        errors = pd.to_numeric(subset["RMSE_macro_std"]).to_numpy()
        positions = np.arange(3)
        ax.errorbar(
            positions,
            means,
            yerr=errors,
            marker="o",
            markersize=4.0,
            capsize=3,
            color=color,
            ecolor=color,
            linewidth=1.1,
        )
        for position, mean in zip(positions, means, strict=True):
            ax.annotate(
                f"{mean:.3f}",
                (position, mean),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
        ax.set_xticks(positions, labels)
        ax.set_ylabel(f"Macroaverage RMSE ({unit})")
        ax.set_title(target)
        ax.grid(axis="y", color="#D8D8D8", alpha=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        spread = max(float(means.max() - means.min()), float(errors.max()) * 4, 1e-3)
        ax.set_ylim(float((means - errors).min()) - 0.35 * spread, float((means + errors).max()) + 0.75 * spread)
    fig.suptitle(
        "Controlled XGBoost feature ablation (lower is better)",
        fontsize=8.0,
        fontweight="bold",
    )
    return save_figure(fig, output_dir, "fig02_ap_twin_feature_ablation")


def plot_workflow(output_dir: Path) -> list[Path]:
    """Draw the manuscript-facing scientific workflow with scientific labels."""

    fig, ax = plt.subplots(figsize=(7.16, 3.15))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    support = "#F0F0F0"
    validation = "#D9EDF7"
    official = "#DFF0D8"
    stress = "#FCE8C3"
    width, height = 0.25, 0.17
    xs = [0.04, 0.375, 0.71]
    ys = [0.72, 0.42, 0.12]

    boxes = [
        (xs[0], ys[0], "Measured AP-RP RSS/RTT\nand floorplan data", support, "-"),
        (xs[1], ys[0], "Measurement-trained AP-Twin\nradio model", validation, "-"),
        (xs[2], ys[0], "Positioning effects\nof AP changes", official, "-"),
        (xs[2], ys[1], "Individual AP and\nAP pair sensitivity", official, "-"),
        (xs[1], ys[1], "Held-out AP, radio map\nsynthesis, and relocation\ncompatibility", validation, "-"),
        (xs[0], ys[1], "Virtual relocation and\ntwin-origin control", validation, "-"),
        (xs[0], ys[2], "Selected relocation on\nheld-out test", official, "-"),
        (xs[1], ys[2], "Residual and link\navailability stress\nanalyses", stress, "-"),
        (xs[2], ys[2], "Prioritize or leave\nunresolved; physical\ntest required", "#FFFFFF", "--"),
    ]
    for x, y, label, color, linestyle in boxes:
        draw_box(ax, x, y, width, height, label, color, linestyle)

    connect(ax, (xs[0] + width, ys[0] + height / 2), (xs[1], ys[0] + height / 2))
    connect(ax, (xs[1] + width, ys[0] + height / 2), (xs[2], ys[0] + height / 2))
    connect(ax, (xs[2] + width / 2, ys[0]), (xs[2] + width / 2, ys[1] + height))
    connect(ax, (xs[2], ys[1] + height / 2), (xs[1] + width, ys[1] + height / 2))
    connect(ax, (xs[1], ys[1] + height / 2), (xs[0] + width, ys[1] + height / 2))
    connect(ax, (xs[0] + width / 2, ys[1]), (xs[0] + width / 2, ys[2] + height))
    connect(ax, (xs[0] + width, ys[2] + height / 2), (xs[1], ys[2] + height / 2))
    connect(ax, (xs[1] + width, ys[2] + height / 2), (xs[2], ys[2] + height / 2))

    legend = [
        Patch(facecolor=support, edgecolor="#444444", label="Supporting"),
        Patch(facecolor=validation, edgecolor="#444444", label="Validation"),
        Patch(facecolor=official, edgecolor="#444444", label="Held-out test"),
        Patch(facecolor=stress, edgecolor="#444444", label="Later stress analysis"),
    ]
    ax.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=False,
        handlelength=1.2,
        columnspacing=1.1,
    )
    return save_figure(fig, output_dir, "fig01_decision_validation_workflow")


def _agreement_code(value: Any, status: str) -> str:
    """Encode exact-set agreement without treating undefined as disagreement."""

    if str(status).lower() != "defined" or value is None or pd.isna(value):
        return "U"
    return "A" if bool(value) else "D"


def plot_decision_fidelity(data: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Plot scenario/branch rank fidelity with exact top-set agreement."""

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.45), constrained_layout=True)
    norm = Normalize(vmin=-1.0, vmax=1.0)
    cmap = mpl.colormaps["RdBu"].copy()
    cmap.set_bad(COLORS["undefined"])

    panels = [
        (
            "individual",
            "Individual AP removal",
            "individual_spearman_rho",
            "individual_spearman_status",
            "individual_top_agreement",
            "individual_top_status",
        ),
        (
            "pair",
            "AP-pair removal",
            "pair_spearman_rho",
            "pair_spearman_status",
            "pair_top_agreement",
            "pair_top_status",
        ),
    ]
    image = None
    for ax, (_, title, rho_col, rho_status, agree_col, agree_status) in zip(axes, panels):
        values = np.full((len(SCENARIO_ORDER), len(BRANCH_ORDER)), np.nan)
        annotations: list[list[str]] = [["" for _ in BRANCH_ORDER] for _ in SCENARIO_ORDER]
        for row_index, scenario in enumerate(SCENARIO_ORDER):
            for column_index, branch in enumerate(BRANCH_ORDER):
                row = data[(data["scenario"] == scenario) & (data["branch"] == branch)].iloc[0]
                rho = pd.to_numeric(row[rho_col], errors="coerce")
                if str(row[rho_status]).lower() == "defined" and np.isfinite(rho):
                    values[row_index, column_index] = float(rho)
                    rho_label = f"{rho:.2f}"
                else:
                    rho_label = "U"
                agreement = _agreement_code(row[agree_col], str(row[agree_status]))
                annotations[row_index][column_index] = f"{rho_label}\n{agreement}"

        image = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
        ax.set_title(title, pad=5)
        ax.set_xticks(range(len(BRANCH_ORDER)), BRANCH_ORDER)
        ax.set_yticks(
            range(len(SCENARIO_ORDER)),
            [SCENARIO_DISPLAY[value] for value in SCENARIO_ORDER],
        )
        ax.set_xticks(np.arange(-0.5, len(BRANCH_ORDER), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(SCENARIO_ORDER), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)
        for row_index in range(len(SCENARIO_ORDER)):
            for column_index in range(len(BRANCH_ORDER)):
                value = values[row_index, column_index]
                text_color = "white" if np.isfinite(value) and abs(value) > 0.55 else "black"
                ax.text(
                    column_index,
                    row_index,
                    annotations[row_index][column_index],
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=6.7,
                )
    assert image is not None
    cbar = fig.colorbar(image, ax=axes, shrink=0.83, pad=0.025)
    cbar.set_label("Spearman rank correlation")
    fig.text(
        0.5,
        -0.01,
        "Cell: correlation / highest-impact set (A = agrees, D = disagrees, U = undefined)",
        ha="center",
        va="top",
        fontsize=6.8,
    )
    return save_figure(fig, output_dir, "fig02_ap_removal_decision_fidelity")


def _draw_floorplan_in_metres(
    ax: plt.Axes,
    floorplan: dict[str, Any],
    scale_m_per_grid_unit: float,
) -> None:
    """Draw a verified vector floorplan in the specified physical coordinate view."""

    for wall in floorplan["walls"]:
        wall_type = wall["type"]
        if wall_type == "h":
            x_values = [wall["x0"], wall["x1"]]
            y_values = [wall["y"], wall["y"]]
        elif wall_type == "v":
            x_values = [wall["x"], wall["x"]]
            y_values = [wall["y0"], wall["y1"]]
        elif wall_type == "segment":
            x_values = [wall["x0"], wall["x1"]]
            y_values = [wall["y0"], wall["y1"]]
        else:
            raise ValueError(f"Unsupported wall type in publication floorplan: {wall_type}")

        external = wall.get("role") == "external"
        ax.plot(
            np.asarray(x_values, dtype=float) * scale_m_per_grid_unit,
            np.asarray(y_values, dtype=float) * scale_m_per_grid_unit,
            color="#494949" if external else "#A7A7A7",
            linewidth=0.85 if external else 0.48,
            solid_capstyle="round",
            zorder=1,
        )

    outer = floorplan["outer_box"]
    x_min = float(outer["x_min"]) * scale_m_per_grid_unit
    x_max = float(outer["x_max"]) * scale_m_per_grid_unit
    y_min = float(outer["y_min"]) * scale_m_per_grid_unit
    y_max = float(outer["y_max"]) * scale_m_per_grid_unit
    x_pad = 0.025 * max(x_max - x_min, 1.0)
    y_pad = 0.035 * max(y_max - y_min, 1.0)
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)


def _annotate_relocation_point(
    ax: plt.Axes,
    x: float,
    y: float,
    label: str,
    offset: tuple[float, float],
    horizontal_alignment: str,
) -> None:
    """Attach a compact coordinate label to an original or selected AP marker."""

    ax.annotate(
        label,
        xy=(x, y),
        xytext=offset,
        textcoords="offset points",
        ha=horizontal_alignment,
        va="bottom" if offset[1] >= 0 else "top",
        fontsize=6.25,
        color="#202020",
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.88,
        },
        zorder=6,
    )


def _plot_relocation_example_panel(
    ax: plt.Axes,
    scenario_data: pd.DataFrame,
    floorplan: dict[str, Any],
    panel_letter: str,
    other_aps: pd.DataFrame | None = None,
) -> None:
    """Plot one frozen candidate set, original AP, and selected relocation."""

    first = scenario_data.iloc[0]
    scale = float(first["scale_m_per_grid_unit"])
    _draw_floorplan_in_metres(ax, floorplan, scale)

    if other_aps is not None:
        ax.scatter(
            other_aps["AP_x_m"],
            other_aps["AP_y_m"],
            s=17,
            marker="D",
            facecolor="#D9DDE1",
            edgecolor="#8E969E",
            linewidth=0.4,
            alpha=0.75,
            zorder=1.8,
        )

    ax.scatter(
        scenario_data["candidate_x_m"],
        scenario_data["candidate_y_m"],
        s=13,
        marker="o",
        facecolor="#B9BDC2",
        edgecolor="#777777",
        linewidth=0.22,
        alpha=0.72,
        zorder=2,
    )

    original = (float(first["original_x_m"]), float(first["original_y_m"]))
    selected = (float(first["selected_x_m"]), float(first["selected_y_m"]))
    ax.annotate(
        "",
        xy=selected,
        xytext=original,
        arrowprops={
            "arrowstyle": "-|>",
            "color": "#333333",
            "linewidth": 1.15,
            "shrinkA": 5.0,
            "shrinkB": 7.0,
            "mutation_scale": 10.0,
        },
        zorder=3,
    )
    ax.scatter(
        [original[0]],
        [original[1]],
        s=62,
        marker="o",
        facecolor=COLORS["measured"],
        edgecolor="white",
        linewidth=0.8,
        zorder=4,
    )
    ax.scatter(
        [selected[0]],
        [selected[1]],
        s=115,
        marker="*",
        facecolor=COLORS["stress"],
        edgecolor="#4A3600",
        linewidth=0.65,
        zorder=5,
    )

    scenario = str(first["scenario"])
    offsets = {
        "apartment": ((6, 7), (-6, -7), "left", "right"),
        "corridor": ((-6, 7), (6, 7), "right", "left"),
        "lecture_theatre": ((6, 7), (-6, -8), "left", "right"),
    }
    original_offset, selected_offset, original_ha, selected_ha = offsets[scenario]
    _annotate_relocation_point(
        ax,
        original[0],
        original[1],
        f"Original AP\n({original[0]:.2f}, {original[1]:.2f}) m",
        original_offset,
        original_ha,
    )
    _annotate_relocation_point(
        ax,
        selected[0],
        selected[1],
        f"Selected relocation\n({selected[0]:.2f}, {selected[1]:.2f}) m",
        selected_offset,
        selected_ha,
    )

    ax.set_title(
        f"({panel_letter}) {first['scenario_display']} - AP{int(first['selected_AP_id'])} "
        f"({int(first['n_candidates'])} candidates)",
        loc="left",
        pad=4,
        fontweight="bold",
    )
    ax.text(
        0.015,
        0.985,
        str(first["outcome_note"]),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.35,
        color="#1B604A",
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": "white",
            "edgecolor": "#A8C9BE",
            "linewidth": 0.45,
            "alpha": 0.9,
        },
        zorder=7,
    )
    ax.set_xlabel("$x$ coordinate (m)")
    ax.set_ylabel("$y$ coordinate (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("#FBFBFA")
    ax.tick_params(direction="out", length=2.3, width=0.6)
    for spine in ax.spines.values():
        spine.set_color("#8A8A8A")
        spine.set_linewidth(0.55)


def plot_relocation_examples(
    data: pd.DataFrame,
    floorplans: dict[str, Any],
    output_dir: Path,
    other_aps: pd.DataFrame | None = None,
    stem: str = "fig05_ap_relocation_examples",
) -> list[Path]:
    """Plot the complete tried candidate sets for three frozen relocations."""

    require_columns(
        data,
        {
            "scenario",
            "scenario_display",
            "candidate_x_m",
            "candidate_y_m",
            "scale_m_per_grid_unit",
            "selected_AP_id",
            "original_x_m",
            "original_y_m",
            "selected_x_m",
            "selected_y_m",
            "n_candidates",
            "outcome_note",
        },
        "relocation_example_data",
    )
    if set(data["scenario"]) != set(RELOCATION_EXAMPLE_SCENARIOS):
        raise RuntimeError("Relocation example scenario inventory changed")
    if other_aps is not None:
        require_columns(
            other_aps,
            {"scenario", "AP_id_raw", "AP_x_m", "AP_y_m", "focal_AP_id"},
            "relocation_other_ap_data",
        )
        if set(other_aps["scenario"]) != set(RELOCATION_EXAMPLE_SCENARIOS):
            raise RuntimeError("Non-focal AP scenario inventory changed")

    fig = plt.figure(figsize=(7.16, 5.45))
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.0, 0.43],
        left=0.075,
        right=0.985,
        bottom=0.105,
        top=0.965,
        wspace=0.20,
        hspace=0.29,
    )
    panel_specs = [
        ("apartment", "a", grid[0, 0]),
        ("lecture_theatre", "b", grid[0, 1]),
        ("corridor", "c", grid[1, :]),
    ]
    for scenario, panel_letter, grid_cell in panel_specs:
        ax = fig.add_subplot(grid_cell)
        scenario_data = data[data["scenario"] == scenario].copy()
        scenario_other_aps = None
        if other_aps is not None:
            scenario_other_aps = other_aps[other_aps["scenario"] == scenario].copy()
        _plot_relocation_example_panel(
            ax,
            scenario_data,
            floorplans[scenario],
            panel_letter,
            scenario_other_aps,
        )

    legend_handles = []
    if other_aps is not None:
        legend_handles.append(
            Line2D(
                [],
                [],
                marker="D",
                linestyle="None",
                markersize=3.8,
                markerfacecolor="#D9DDE1",
                markeredgecolor="#8E969E",
                markeredgewidth=0.4,
                label="Other APs",
            )
        )
    legend_handles.extend([
        Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            markersize=4.2,
            markerfacecolor="#B9BDC2",
            markeredgecolor="#777777",
            markeredgewidth=0.35,
            label="Tried candidates",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            markersize=6.0,
            markerfacecolor=COLORS["measured"],
            markeredgecolor="white",
            label="Original AP",
        ),
        Line2D(
            [],
            [],
            marker="*",
            linestyle="None",
            markersize=9.0,
            markerfacecolor=COLORS["stress"],
            markeredgecolor="#4A3600",
            label="Selected relocation",
        ),
    ])
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=len(legend_handles),
        frameon=False,
        handletextpad=0.45,
        columnspacing=1.35 if other_aps is not None else 1.8,
    )
    return save_figure(fig, output_dir, stem)


def plot_relocation_evidence(data: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Plot selection, official evidence, and stress evidence as distinct panels."""

    selected = data[data["decision_status"] == "validation_selected_virtual_relocation"].copy()
    selected["scenario"] = pd.Categorical(
        selected["scenario"], categories=[s for s in SCENARIO_ORDER if s != "office"], ordered=True
    )
    selected = selected.sort_values("scenario").reset_index(drop=True)
    y = np.arange(len(selected))

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 3.65), sharey=True, constrained_layout=True)

    ax = axes[0]
    ax.errorbar(
        selected["validation_delta_vs_twin_origin_RMSE_m_mean"],
        y,
        xerr=selected["validation_delta_vs_twin_origin_RMSE_m_std"],
        fmt="o",
        color=COLORS["validation"],
        ecolor=COLORS["validation"],
        capsize=2,
        markersize=4,
    )
    ax.axvline(0, color="#555555", linewidth=0.7)
    ax.set_title("(a) Validation selection")
    ax.set_xlabel("Relocation - twin-origin RMSE (m)")
    ax.set_yticks(y, [SCENARIO_DISPLAY[str(value)] for value in selected["scenario"]])
    ax.grid(axis="x", alpha=0.35)

    ax = axes[1]
    offset = 0.11
    ax.errorbar(
        selected["official_relocation_minus_measured_RMSE_m_mean"],
        y - offset,
        xerr=selected["official_relocation_minus_measured_RMSE_m_std"],
        fmt="o",
        color=COLORS["measured"],
        ecolor=COLORS["measured"],
        capsize=2,
        markersize=4,
        label="vs measured original",
    )
    ax.errorbar(
        selected["official_relocation_minus_twin_origin_RMSE_m_mean"],
        y + offset,
        xerr=selected["official_relocation_minus_twin_origin_RMSE_m_std"],
        fmt="s",
        color=COLORS["twin"],
        ecolor=COLORS["twin"],
        capsize=2,
        markersize=3.8,
        label="vs twin-origin",
    )
    ax.axvline(0, color="#555555", linewidth=0.7)
    ax.set_title("(b) Held-out test evaluation")
    ax.set_xlabel("Relocation - control RMSE (m)")
    ax.grid(axis="x", alpha=0.35)
    ax.legend(frameon=False, loc="upper left")

    ax = axes[2]
    ax.errorbar(
        selected["residual_robustness_frequency_mean"],
        y - offset,
        xerr=selected["residual_robustness_frequency_std"],
        fmt="o",
        color=COLORS["stress"],
        ecolor=COLORS["stress"],
        capsize=2,
        markersize=4,
        label="Residual: vs measured original",
    )
    ax.errorbar(
        selected["link_aware_primary_frequency_mean"],
        y + offset,
        xerr=selected["link_aware_primary_frequency_std"],
        fmt="s",
        color=COLORS["official"],
        ecolor=COLORS["official"],
        capsize=2,
        markersize=3.8,
        label="Link availability: vs twin-origin",
    )
    ax.set_xlim(-0.03, 1.03)
    ax.set_title("(c) Later stress analyses")
    ax.set_xlabel("Modeled event frequency")
    ax.grid(axis="x", alpha=0.35)
    ax.legend(frameon=False, loc="upper left")
    return save_figure(fig, output_dir, "fig03_relocation_evidence_hierarchy")


def plot_link_availability(
    representation: pd.DataFrame,
    relocation: pd.DataFrame,
    output_dir: Path,
) -> list[Path]:
    """Plot the availability ladder and fixed-link versus link-aware changes."""

    require_columns(
        representation,
        {"modality", "representation", "log_loss_mean", "log_loss_std", "ladder_order"},
        "cp10_representation_summary",
    )
    representation = representation.sort_values(["ladder_order", "modality"]).copy()
    labels = {
        "prevalence": "Prevalence",
        "geometry": "Geometry",
        "geometry_path_obstruction": "Geometry + path",
        "full_wall_context": "Full wall context",
    }
    order = ["prevalence", "geometry", "geometry_path_obstruction", "full_wall_context"]

    selected = relocation[
        relocation["decision_status"] == "validation_selected_virtual_relocation"
    ].copy()
    selected["scenario"] = pd.Categorical(
        selected["scenario"], categories=[s for s in SCENARIO_ORDER if s != "office"], ordered=True
    )
    selected = selected.sort_values("scenario").reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.35), constrained_layout=True)
    ax = axes[0]
    x = np.arange(len(order))
    offset = 0.09
    for modality, marker, color, shift in [
        ("RSS", "o", COLORS["measured"], -offset),
        ("RTT", "s", COLORS["twin"], offset),
    ]:
        subset = representation[representation["modality"] == modality].set_index("representation")
        means = [float(subset.loc[item, "log_loss_mean"]) for item in order]
        stds = [float(subset.loc[item, "log_loss_std"]) for item in order]
        ax.errorbar(
            x + shift,
            means,
            yerr=stds,
            fmt=marker + "-",
            color=color,
            capsize=2,
            markersize=4,
            label=modality,
        )
    ax.set_xticks(x, [labels[item] for item in order], rotation=18, ha="right")
    ax.set_ylabel("Macroaverage log loss across links")
    ax.set_title("(a) Availability representation")
    ax.grid(axis="y", alpha=0.35)
    ax.legend(frameon=False)

    ax = axes[1]
    y = np.arange(len(selected))
    offset = 0.11
    ax.errorbar(
        selected["validation_delta_vs_twin_origin_RMSE_m_mean"],
        y - offset,
        xerr=selected["validation_delta_vs_twin_origin_RMSE_m_std"],
        fmt="o",
        color=COLORS["validation"],
        ecolor=COLORS["validation"],
        capsize=2,
        markersize=4,
        label="Validation, fixed links",
    )
    ax.errorbar(
        selected["link_aware_delta_vs_twin_origin_RMSE_m_mean"],
        y + offset,
        xerr=selected["link_aware_delta_vs_twin_origin_RMSE_m_std"],
        fmt="s",
        color=COLORS["stress"],
        ecolor=COLORS["stress"],
        capsize=2,
        markersize=3.8,
        label="Validation, sampled links",
    )
    ax.axvline(0, color="#555555", linewidth=0.7)
    ax.set_yticks(y, [SCENARIO_DISPLAY[str(value)] for value in selected["scenario"]])
    ax.set_xlabel("Relocation - twin-origin RMSE (m)")
    ax.set_title("(b) Effect of sampled links")
    ax.grid(axis="x", alpha=0.35)
    ax.legend(frameon=False, loc="lower left")
    return save_figure(fig, output_dir, "fig04_link_availability_and_relocation_stress")


# ============================================================
# Section 5 - Publication tables
# ============================================================

def latex_escape(value: Any) -> str:
    """Escape compact table text for LaTeX."""

    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text


def metric_text(mean: Any, std: Any, digits: int = 3) -> str:
    """Format mean and fixed-seed/model-combination sample standard deviation."""

    if pd.isna(mean):
        return "--"
    if pd.isna(std):
        return f"{float(mean):.{digits}f}"
    return f"{float(mean):.{digits}f} $\\pm$ {float(std):.{digits}f}"


def rho_text(value: Any, status: str) -> str:
    """Format a defined rank statistic or preserve it as unavailable."""

    if str(status).lower() != "defined" or pd.isna(value):
        return "--"
    return f"{float(value):.2f}"


def agreement_text(value: Any, status: str) -> str:
    """Format exact-set agreement while preserving undefined cases."""

    code = _agreement_code(value, status)
    return {"A": "Yes", "D": "No", "U": "--"}[code]


def write_ap_twin_model_performance_latex(data: pd.DataFrame, path: Path) -> None:
    """Write the verified previous AP-Twin model comparison."""

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{" + TABLE_CAPTIONS["table00_ap_twin_model_performance"] + "}",
        r"\label{tab:ap_twin_model_performance}",
        r"\small",
        r"\setlength{\tabcolsep}{5.0pt}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Target & Model & Macroaveraged RMSE & Macroaveraged MAE & Macroaveraged $P_{95}$ \\",
        r"\midrule",
    ]
    for target in ["RSS", "RTT"]:
        subset = data[data["target"] == target]
        for row_index, row in enumerate(subset.itertuples(index=False)):
            target_label = f"{target} ({'dB' if target == 'RSS' else 'm'})" if row_index == 0 else ""
            lines.append(
                f"{target_label} & {latex_escape(row.model_display)} & "
                f"{metric_text(row.RMSE_macro, row.RMSE_macro_std)} & "
                f"{metric_text(row.MAE_macro, row.MAE_macro_std)} & "
                f"{metric_text(row.P95_macro, row.P95_macro_std)} \\\\"
            )
        if target == "RSS":
            lines.append(r"\midrule")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\vspace{1mm}",
            r"\begin{minipage}{0.98\textwidth}\scriptsize The hybrid CNN--LAMS evaluation contains 1,640 AP--RP geometries; the other rows contain 1,641. These are results from the previous AP-Twin study, not newly selected models or results from the present decision experiments.\end{minipage}",
            r"\end{table*}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_training_protocol_latex(data: pd.DataFrame, path: Path) -> None:
    """Write the compact model-training and propagation inventory."""

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{" + TABLE_CAPTIONS["table00_training_and_evaluation_protocol"] + "}",
        r"\label{tab:training_protocol}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{2.8cm}>{\raggedright\arraybackslash}p{3.2cm}>{\raggedright\arraybackslash}p{1.7cm}c>{\raggedright\arraybackslash}p{2.8cm}>{\raggedright\arraybackslash}p{3.4cm}}",
        r"\toprule",
        r"Stage & Model or input & Held-out unit & Seeds & Fits or simulations & Data used \\",
        r"\midrule",
    ]
    for row in data.itertuples(index=False):
        lines.append(
            f"{latex_escape(row.stage)} & {row.model_or_input} & "
            f"{row.held_out_unit} & {row.seeds} & {row.scale} & "
            f"{row.data_role} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_scope_latex(data: pd.DataFrame, path: Path) -> None:
    """Write the dataset/protocol table as a two-column LaTeX table."""

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{" + TABLE_CAPTIONS["table01_data_and_protocol_scope"] + "}",
        r"\label{tab:data_protocol_scope}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrrl}",
        r"\toprule",
        r"Scenario & APs & Scale (m/grid) & Val. RPs & Test RPs & Candidates & Relocation status \\",
        r"\midrule",
    ]
    for row in data.itertuples(index=False):
        status = "Selected" if row.relocation_decision == "validation_selected_virtual_relocation" else "Unavailable (tie)"
        lines.append(
            f"{latex_escape(row.scenario_display)} & {row.n_APs:d} & "
            f"{row.scale_m_per_grid_unit:.3f} & {row.n_validation_query_RPs:d} & "
            f"{row.n_official_test_query_RPs:d} & {row.n_virtual_candidates:d} & {status} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_decision_latex(data: pd.DataFrame, path: Path) -> None:
    """Write exact AP/AP-pair decision-fidelity evidence as LaTeX."""

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{" + TABLE_CAPTIONS["table02_ap_decision_fidelity"] + "}",
        r"\label{tab:decision_fidelity}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Scenario & Method & AP $\rho$ & AP top & AP fail M/T & Pair $\rho$ & Pair top & Ranked pairs & Pair fail M/T \\",
        r"\midrule",
    ]
    for row in data.itertuples(index=False):
        lines.append(
            f"{latex_escape(row.scenario_display)} & {row.branch} & "
            f"{rho_text(row.individual_spearman_rho, row.individual_spearman_status)} & "
            f"{agreement_text(row.individual_top_agreement, row.individual_top_status)} & "
            f"{row.individual_failure_APs_measured:d}/{row.individual_failure_APs_twin:d} & "
            f"{rho_text(row.pair_spearman_rho, row.pair_spearman_status)} & "
            f"{agreement_text(row.pair_top_agreement, row.pair_top_status)} & "
            f"{row.pairs_ranked:d}/{row.pairs_total:d} & "
            f"{row.pair_failure_pairs_measured:d}/{row.pair_failure_pairs_twin:d} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_relocation_latex(data: pd.DataFrame, path: Path) -> None:
    """Write the evidence-tiered relocation table as LaTeX."""

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{" + TABLE_CAPTIONS["table03_relocation_credibility"] + "}",
        r"\label{tab:relocation_credibility}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\textit{(a) Validation decision and held-out test results}\par\smallskip",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Scenario & AP: origin $\rightarrow$ virtual (m) & Val. R-O & Test O-M & Test R-M & Test R-O \\",
        r"\midrule",
    ]
    for row in data.itertuples(index=False):
        if row.decision_status != "validation_selected_virtual_relocation":
            lines.append(f"{latex_escape(row.scenario_display)} & Unavailable (AP-selection tie) & -- & -- & -- & -- \\\\")
            continue
        coordinate = (
            f"AP{int(row.selected_AP_id)}: "
            f"({row.original_x_m:.2f},{row.original_y_m:.2f}) $\\rightarrow$ "
            f"({row.relocated_x_m:.2f},{row.relocated_y_m:.2f})"
        )
        lines.append(
            f"{latex_escape(row.scenario_display)} & {coordinate} & "
            f"{metric_text(row.validation_delta_vs_twin_origin_RMSE_m_mean, row.validation_delta_vs_twin_origin_RMSE_m_std)} & "
            f"{metric_text(row.official_twin_origin_minus_measured_RMSE_m_mean, row.official_twin_origin_minus_measured_RMSE_m_std)} & "
            f"{metric_text(row.official_relocation_minus_measured_RMSE_m_mean, row.official_relocation_minus_measured_RMSE_m_std)} & "
            f"{metric_text(row.official_relocation_minus_twin_origin_RMSE_m_mean, row.official_relocation_minus_twin_origin_RMSE_m_std)} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\par\medskip",
            r"\textit{(b) Modeled stress results and failures}\par\smallskip",
            r"\begin{tabular}{lccccc}",
            r"\toprule",
            r"Scenario & Residual event vs. M & Link R-O & Link event vs. O & Test failures R/O & Link failures O/R \\",
            r"\midrule",
        ]
    )
    for row in data.itertuples(index=False):
        if row.decision_status != "validation_selected_virtual_relocation":
            lines.append(f"{latex_escape(row.scenario_display)} & -- & -- & -- & -- & -- \\\\")
            continue
        official_fail = (
            f"{int(round(row.official_relocation_failed_RPs_mean))}/"
            f"{int(round(row.official_twin_origin_failed_RPs_mean))}"
        )
        if not (
            np.isclose(row.link_aware_origin_success_frequency_mean, 1.0)
            and np.isclose(row.link_aware_relocation_success_frequency_mean, 1.0)
        ):
            raise RuntimeError(
                "Expected no link-aware positioning failures in the saved simulations"
            )
        lines.append(
            f"{latex_escape(row.scenario_display)} & "
            f"{metric_text(row.residual_robustness_frequency_mean, row.residual_robustness_frequency_std)} & "
            f"{metric_text(row.link_aware_delta_vs_twin_origin_RMSE_m_mean, row.link_aware_delta_vs_twin_origin_RMSE_m_std)} & "
            f"{metric_text(row.link_aware_primary_frequency_mean, row.link_aware_primary_frequency_std, digits=6)} & "
            f"{official_fail} & None \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\vspace{1mm}",
            r"\begin{minipage}{0.98\textwidth}\scriptsize M: measured original; O: twin-origin; R: relocation. The residual event requires success for every RP and improvement relative to M. The link event requires success for every RP under O and R and improvement relative to O. No link availability simulation produced a positioning failure for O or R. Frequencies are model conditional and are not physical trials.\end{minipage}",
            r"\end{table*}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


# ============================================================
# Section 6 - Output traceability
# ============================================================

def write_asset_manifest(output_root: Path, manifest_path: Path) -> Path:
    """Record every publication output and its canonical lineage."""

    records: list[dict[str, Any]] = []
    definitions = [
        (
            "F01",
            "figure",
            "figures/fig01_ap_twin_learning_pipeline",
            "author_supplied_ap_twin_pipeline_provenance;ap_twin_pipeline_spec;vector_floorplans",
            "Faithfully redraw the author-provided six-stage AP-Twin construction and evaluation sequence as a publication vector; draw six floorplan thumbnails from the verified vector asset.",
            FIGURE_CAPTIONS["fig01_ap_twin_learning_pipeline"],
        ),
        (
            "F02",
            "figure",
            "figures/fig02_ap_twin_feature_ablation",
            "ap_twin_xgb_feature_ladder;ap_twin_xgb_training_script;ap_twin_common_training",
            "Filter the unweighted geometry-level XGBoost rows for the fixed 9-, 13-, and 21-feature ladder; plot macroaveraged RMSE mean and sample standard deviation across seeds.",
            FIGURE_CAPTIONS["fig02_ap_twin_feature_ablation"],
        ),
        (
            "F03",
            "figure",
            "figures/fig01_decision_validation_workflow",
            "cp1_frozen_config;cp3_rank_summary;cp5_pair_rank_summary;cp8_validation_protocol;cp8_official_comparisons;cp11_propagation_summary",
            "Conceptual synthesis of the frozen scientific stages and evidence hierarchy; no numerical transformation.",
            FIGURE_CAPTIONS["fig01_decision_validation_workflow"],
        ),
        (
            "F04",
            "figure",
            "figures/fig02_ap_removal_decision_fidelity",
            "cp3_ap_comparison;cp3_rank_summary;cp5_pair_rank_summary",
            "Arrange canonical within-scenario Spearman values by branch; derive exact individual-AP top sets from rank=1; preserve undefined cells.",
            FIGURE_CAPTIONS["fig02_ap_removal_decision_fidelity"],
        ),
        (
            "F05",
            "figure",
            "figures/fig03_relocation_evidence_hierarchy",
            "cp8_validation_decisions;cp8_candidate_per_seed;cp8_control_per_seed;cp8_official_comparisons;cp8_robustness_summary;cp11_propagation_summary",
            "Pair selected-candidate and twin-origin validation RMSE by fixed seed; display saved held-out test and stress means with their saved or derived sample standard deviations.",
            FIGURE_CAPTIONS["fig03_relocation_evidence_hierarchy"],
        ),
        (
            "F06",
            "figure",
            "figures/fig04_link_availability_and_relocation_stress",
            "cp10_representation_summary;cp8_candidate_per_seed;cp8_control_per_seed;cp11_propagation_summary",
            "Plot the frozen CP10 representation ladder and compare fixed-link validation with link-aware post-selection relocation changes without merging evidence levels.",
            FIGURE_CAPTIONS["fig04_link_availability_and_relocation_stress"],
        ),
        (
            "F07",
            "figure",
            "figures/fig05_ap_relocation_examples",
            "cp8_candidate_inventory;cp8_validation_protocol;cp8_validation_decisions;cp8_official_comparisons;vector_floorplans",
            "Render the complete frozen candidate inventories for Apartment, Corridor, and Lecture Theatre in physical metres; mark the original and selected AP coordinates; retain only outcome labels directly supported by both held-out test comparisons.",
            FIGURE_CAPTIONS["fig05_ap_relocation_examples"],
        ),
        (
            "F08",
            "figure",
            "figures/fig05_ap_relocation_examples_with_other_aps",
            "cp8_candidate_inventory;cp8_validation_protocol;cp8_validation_decisions;cp8_official_comparisons;vector_floorplans;publication_ap_coordinates",
            "Retain the F07 relocation panels and add every non-focal AP from the authoritative scenario AP registries as subordinate pale diamond markers.",
            FIGURE_CAPTIONS["fig05_ap_relocation_examples_with_other_aps"],
        ),
        (
            "T01",
            "table",
            "tables/table00_ap_twin_model_performance",
            "ap_twin_geometry_model_performance",
            "Filter the verified geometry-level selected-family rows; retain macroaveraged RMSE, MAE, P95, fixed-seed sample standard deviations, and evaluation populations.",
            TABLE_CAPTIONS["table00_ap_twin_model_performance"],
        ),
        (
            "T02",
            "table",
            "tables/table00_training_and_evaluation_protocol",
            "cp6_training_runs;cp8a_training_runs;cp10_training_runs;cp11_model_metrics;cp11_propagation_combinations",
            "Validate fixed AP and seed inventories, count completed held-out model fits, and preserve the Cartesian model-combination and Monte Carlo scales without interpreting them as physical replication.",
            TABLE_CAPTIONS["table00_training_and_evaluation_protocol"],
        ),
        (
            "T03",
            "table",
            "tables/table01_data_and_protocol_scope",
            "cp1_frozen_config;cp1_validation_metrics;cp2_positioning_metrics;cp3_rank_summary;cp8_validation_protocol;cp8_validation_decisions",
            "Join scenario scales, AP counts, query-RP counts, frozen candidate inventory, and relocation-decision status by scenario.",
            TABLE_CAPTIONS["table01_data_and_protocol_scope"],
        ),
        (
            "T04",
            "table",
            "tables/table02_ap_decision_fidelity",
            "cp3_ap_comparison;cp3_rank_summary;cp5_pair_rank_summary",
            "Join canonical individual and pair rank results; derive exact individual top sets and count failure-causing removals.",
            TABLE_CAPTIONS["table02_ap_decision_fidelity"],
        ),
        (
            "T05",
            "table",
            "tables/table03_relocation_credibility",
            "cp1_frozen_config;cp8_validation_protocol;cp8_validation_decisions;cp8_candidate_per_seed;cp8_control_per_seed;cp8_official_comparisons;cp8_official_metrics;cp8_robustness_summary;cp11_propagation_summary",
            "Convert original grid coordinates with fixed scenario scales; pair validation seeds; retain held-out test and later stress quantities in separate columns.",
            TABLE_CAPTIONS["table03_relocation_credibility"],
        ),
    ]
    for asset_id, kind, base, sources, transformation, caption in definitions:
        suffixes = [".pdf", ".png"] if kind == "figure" else [".csv", ".tex"]
        for suffix in suffixes:
            path = output_root / f"{base}{suffix}"
            if not path.is_file():
                raise FileNotFoundError(f"Expected publication asset is missing: {path}")
            records.append(
                {
                    "asset_id": asset_id,
                    "asset_type": kind,
                    "format": suffix.lstrip("."),
                    "output_path": path.relative_to(output_root).as_posix(),
                    "canonical_source_keys": sources,
                    "source_manifest": manifest_path.name,
                    "build_script": Path(__file__).name,
                    "transformation": transformation,
                    "caption": caption,
                    "sha256": sha256(path),
                    "bytes": path.stat().st_size,
                }
            )
    output_path = output_root / "figure_table_index.csv"
    pd.DataFrame(records).to_csv(output_path, index=False)
    return output_path


def build_assets(source_root: Path, output_root: Path, manifest_path: Path) -> None:
    """Run the complete deterministic publication build."""

    configure_matplotlib()
    manifest = load_source_manifest(manifest_path)
    print("[publication] Verifying canonical sources...", flush=True)
    sources = verify_sources(source_root, manifest)

    print("[publication] Building compact publication datasets...", flush=True)
    model_performance = build_ap_twin_model_performance_table(sources)
    feature_ablation = build_ap_twin_feature_ablation(sources)
    protocol = build_training_protocol_table(sources)
    scope = build_scope_table(sources)
    decision = build_decision_fidelity_table(sources)
    relocation = build_relocation_table(sources)
    relocation_examples = build_relocation_example_data(sources)
    relocation_other_aps = build_relocation_other_ap_data(sources, relocation_examples)
    representation = read_csv(sources, "cp10_representation_summary")

    figure_dir = output_root / "figures"
    source_data_dir = figure_dir / "source_data"
    table_dir = output_root / "tables"
    source_data_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    pipeline_spec = read_csv(sources, "ap_twin_pipeline_spec")
    floorplans = read_json(sources, "vector_floorplans")
    pipeline_spec.to_csv(
        source_data_dir / "fig01_ap_twin_learning_pipeline.csv", index=False
    )
    feature_ablation.to_csv(
        source_data_dir / "fig02_ap_twin_feature_ablation.csv", index=False
    )
    decision.to_csv(source_data_dir / "fig02_ap_removal_decision_fidelity.csv", index=False)
    relocation.to_csv(source_data_dir / "fig03_relocation_evidence_hierarchy.csv", index=False)
    representation.to_csv(source_data_dir / "fig04_availability_representation.csv", index=False)
    relocation[
        [
            "scenario",
            "validation_delta_vs_twin_origin_RMSE_m_mean",
            "validation_delta_vs_twin_origin_RMSE_m_std",
            "link_aware_delta_vs_twin_origin_RMSE_m_mean",
            "link_aware_delta_vs_twin_origin_RMSE_m_std",
        ]
    ].to_csv(source_data_dir / "fig04_relocation_stress.csv", index=False)
    relocation_examples[
        [
            "scenario",
            "scenario_display",
            "candidate_id",
            "candidate_x_m",
            "candidate_y_m",
            "scale_m_per_grid_unit",
            "selected_AP_id",
            "is_selected_candidate",
            "original_x_m",
            "original_y_m",
            "selected_x_m",
            "selected_y_m",
            "n_candidates",
            "heldout_test_delta_vs_measured_m",
            "heldout_test_delta_vs_twin_origin_m",
            "outcome_note",
        ]
    ].to_csv(source_data_dir / "fig05_ap_relocation_examples.csv", index=False)
    relocation_other_aps.to_csv(
        source_data_dir / "fig05_ap_relocation_other_aps.csv", index=False
    )

    print("[publication] Rendering eight figures...", flush=True)
    plot_ap_twin_learning_pipeline(pipeline_spec, floorplans, figure_dir)
    plot_ap_twin_feature_ablation(feature_ablation, figure_dir)
    plot_workflow(figure_dir)
    plot_decision_fidelity(decision, figure_dir)
    plot_relocation_evidence(relocation, figure_dir)
    plot_link_availability(representation, relocation, figure_dir)
    plot_relocation_examples(relocation_examples, floorplans, figure_dir)
    plot_relocation_examples(
        relocation_examples,
        floorplans,
        figure_dir,
        other_aps=relocation_other_aps,
        stem="fig05_ap_relocation_examples_with_other_aps",
    )

    print("[publication] Writing five tables...", flush=True)
    model_performance.to_csv(
        table_dir / "table00_ap_twin_model_performance.csv", index=False
    )
    protocol.to_csv(
        table_dir / "table00_training_and_evaluation_protocol.csv", index=False
    )
    scope.to_csv(table_dir / "table01_data_and_protocol_scope.csv", index=False)
    decision.to_csv(table_dir / "table02_ap_decision_fidelity.csv", index=False)
    relocation.to_csv(table_dir / "table03_relocation_credibility.csv", index=False)
    write_ap_twin_model_performance_latex(
        model_performance, table_dir / "table00_ap_twin_model_performance.tex"
    )
    write_training_protocol_latex(
        protocol, table_dir / "table00_training_and_evaluation_protocol.tex"
    )
    write_scope_latex(scope, table_dir / "table01_data_and_protocol_scope.tex")
    write_decision_latex(decision, table_dir / "table02_ap_decision_fidelity.tex")
    write_relocation_latex(relocation, table_dir / "table03_relocation_credibility.tex")

    asset_manifest = write_asset_manifest(output_root, manifest_path)
    print(f"[publication] Saved asset manifest: {asset_manifest}", flush=True)


def parse_args() -> argparse.Namespace:
    """Parse explicit source and output roots for development or public release."""

    script_dir = Path(__file__).resolve().parent
    development_root = script_dir.parents[1]
    release_root = script_dir.parent
    # Prefer the self-contained release whenever this copied script is run
    # from public_release/scripts, even if that release sits inside a checkout.
    if (release_root / "canonical").is_dir():
        default_source_root = release_root / "canonical"
        default_output_root = release_root / "paper"
    elif (development_root / "outputs").is_dir():
        default_source_root = development_root
        default_output_root = development_root / "paper"
    else:
        default_source_root = Path.cwd()
        default_output_root = Path.cwd() / "paper"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=default_source_root,
        help="Root under which source_path entries from the manifest are resolved.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=default_output_root,
        help="Root receiving figures/, tables/, and figure_table_index.csv.",
    )
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=script_dir / "figure_table_source_index.csv",
        help="Hash-locked canonical source manifest.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point."""

    args = parse_args()
    build_assets(
        source_root=args.source_root.resolve(),
        output_root=args.output_root.resolve(),
        manifest_path=args.source_manifest.resolve(),
    )


if __name__ == "__main__":
    main()
