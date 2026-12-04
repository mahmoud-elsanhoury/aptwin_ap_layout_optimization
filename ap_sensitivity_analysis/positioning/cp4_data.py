# ============================================================
# positioning/cp4_data.py
# ------------------------------------------------------------
# Purpose:
# - Verify the geometry-only and wall-context seed-22 link domains.
# - Prepare geometry-only twin RSS/RTT inputs using frozen CP2 validity logic.
#
# Scientific protocol:
# - Require identical official-test AP-RP coordinate-link populations.
# - Require identical measured truth attached to those links.
# - Preserve the CP2 independent RSS/RTT validity rules.
# ============================================================

"""Prediction-domain verification and geometry-only input preparation for CP4."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from positioning.cp2_data import (
    COORDINATE_LINK_KEYS,
    GEOMETRY_TEST_RELATIVE_PATH,
    PREDICTION_RELATIVE_PATH,
    _prepare_twin_modalities,
    validate_prediction_link_matching,
)


GEOMETRY_ONLY_PREDICTION_RELATIVE_PATH = Path(
    "output_csvs/predictions/xgb_geom_only_seed22_geometry_test_predictions.csv"
)


@dataclass(frozen=True)
class CP4GeometryTwinData:
    geometry_only_rss: pd.DataFrame
    geometry_only_rtt: pd.DataFrame
    link_domain_audit: pd.DataFrame
    input_paths: tuple[Path, ...]


def _validate_artifact_contract(
    predictions: pd.DataFrame,
    expected_model: str,
) -> None:
    required = set(COORDINATE_LINK_KEYS).union(
        {"RSS_true", "RTT_true", "RSS_pred", "RTT_pred", "family", "model", "level", "seed"}
    )
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError(f"Prediction artifact is missing columns: {missing}")
    if predictions.duplicated(COORDINATE_LINK_KEYS).any():
        raise RuntimeError(f"{expected_model} contains duplicate AP-RP coordinate links")
    expected = {
        "family": {"XGBoost"},
        "model": {expected_model},
        "level": {"geometry"},
        "seed": {22},
    }
    for column, expected_values in expected.items():
        actual = set(predictions[column].unique())
        if actual != expected_values:
            raise RuntimeError(
                f"Unexpected {expected_model} {column}: {actual}; expected {expected_values}"
            )


def validate_matching_prediction_domains(
    geometry_only: pd.DataFrame,
    wall_context: pd.DataFrame,
) -> pd.DataFrame:
    """Require exact link-domain identity before any CP4 positioning is run."""
    _validate_artifact_contract(geometry_only, "XGB_GEOM_ONLY")
    _validate_artifact_contract(wall_context, "XGB_WALL_CONTEXT")
    truth_columns = ["RSS_true", "RTT_true"]
    matched = geometry_only[COORDINATE_LINK_KEYS + truth_columns].merge(
        wall_context[COORDINATE_LINK_KEYS + truth_columns],
        on=COORDINATE_LINK_KEYS,
        how="outer",
        suffixes=("_geometry_only", "_wall_context"),
        validate="one_to_one",
        indicator=True,
    )
    domain_counts = matched["_merge"].value_counts().to_dict()
    if set(matched["_merge"].unique()) != {"both"}:
        raise RuntimeError(
            "Geometry-only/wall-context official-test link-domain mismatch: "
            f"{domain_counts}"
        )
    for target in truth_columns:
        if not np.allclose(
            matched[f"{target}_geometry_only"],
            matched[f"{target}_wall_context"],
            rtol=0.0,
            atol=1e-12,
        ):
            raise RuntimeError(
                f"Geometry-only/wall-context measured {target} values disagree"
            )

    rows: list[dict] = []
    for scenario, group in geometry_only.groupby("scenario", sort=True):
        wall_group = wall_context.loc[wall_context["scenario"] == scenario]
        rows.append(
            {
                "scenario": scenario,
                "geometry_only_links": int(len(group)),
                "wall_context_links": int(len(wall_group)),
                "link_domain_differences": 0,
                "measured_truth_differences": 0,
                "n_existing_aps": int(group["AP_id_raw"].nunique()),
                "n_test_rps": int(group[["RX_x", "RX_y"]].drop_duplicates().shape[0]),
            }
        )
    return pd.DataFrame(rows)


def prepare_cp4_geometry_only_twin(reference_repo: Path) -> CP4GeometryTwinData:
    """Load geometry-only predictions and apply the frozen CP2 twin preparation."""
    reference_repo = Path(reference_repo).resolve()
    geometry_path = reference_repo / GEOMETRY_TEST_RELATIVE_PATH
    geometry_prediction_path = reference_repo / GEOMETRY_ONLY_PREDICTION_RELATIVE_PATH
    wall_prediction_path = reference_repo / PREDICTION_RELATIVE_PATH

    geometry_test = pd.read_csv(geometry_path)
    geometry_predictions = pd.read_csv(geometry_prediction_path)
    wall_predictions = pd.read_csv(wall_prediction_path)
    link_domain_audit = validate_matching_prediction_domains(
        geometry_predictions,
        wall_predictions,
    )

    # Reuse the CP2 official-test matching as the authoritative link-to-rp_key
    # bridge. Domain identity then transfers the same RP keys to geometry-only.
    wall_matched = validate_prediction_link_matching(wall_predictions, geometry_test)
    rp_lookup = wall_matched[COORDINATE_LINK_KEYS + ["rp_key"]]
    geometry_matched = geometry_predictions.merge(
        rp_lookup,
        on=COORDINATE_LINK_KEYS,
        how="inner",
        validate="one_to_one",
    )
    if len(geometry_matched) != len(geometry_predictions):
        raise RuntimeError("Geometry-only predictions did not receive one RP key per link")
    geometry_only_rss, geometry_only_rtt = _prepare_twin_modalities(geometry_matched)
    return CP4GeometryTwinData(
        geometry_only_rss=geometry_only_rss,
        geometry_only_rtt=geometry_only_rtt,
        link_domain_audit=link_domain_audit,
        input_paths=(geometry_path, geometry_prediction_path, wall_prediction_path),
    )
