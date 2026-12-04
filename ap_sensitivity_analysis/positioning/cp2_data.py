# ============================================================
# positioning/cp2_data.py
# ------------------------------------------------------------
# Purpose:
# - Prepare official-test measured and AP-Twin geometry inputs for CP2.
#
# Scientific protocol:
# - Aggregate measured RSS and RTT independently from official test scans.
# - Keep the twin conditional on saved existing-link predictions.
# - Apply measured and twin validity independently.
# - Preserve legacy coordinates and add the frozen physical-metre view.
# ============================================================

"""Official-test data and link preparation for positioning fidelity."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from positioning.data_preparation import (
    RSS_SENTINEL_DBM,
    RTT_SENTINEL_MM,
    SCENARIO_SCALES_M_PER_GRID_UNIT,
    _find_measurement_columns,
    _make_rp_key,
    valid_rtt_sentinel_mask,
)


RAW_TEST_PATHS = {
    "apartment": Path("data/first_batch/database_apartment_test.csv"),
    "building": Path("data/first_batch/database_building_test.csv"),
    "office": Path("data/first_batch/database_office_test.csv"),
    "corridor": Path("data/second_batch/database_corridor_test.csv"),
    "lecture_theatre": Path("data/second_batch/database_lecture_theatre_test.csv"),
    "office2": Path("data/second_batch/database_office2_test.csv"),
}

PREDICTION_RELATIVE_PATH = Path(
    "output_csvs/predictions/xgb_wall_context_seed22_geometry_test_predictions.csv"
)
GEOMETRY_TEST_RELATIVE_PATH = Path("output_csvs/processed_features/geometry_test.csv")

LINK_KEYS = ["scenario", "rp_key", "AP_id_raw"]
COORDINATE_LINK_KEYS = [
    "scenario",
    "AP_id_raw",
    "AP_x",
    "AP_y",
    "RX_x",
    "RX_y",
]


@dataclass(frozen=True)
class CP2PreparedData:
    measured_rss: pd.DataFrame
    measured_rtt: pd.DataFrame
    twin_rss: pd.DataFrame
    twin_rtt: pd.DataFrame
    test_rps: pd.DataFrame
    link_audit: pd.DataFrame
    input_paths: tuple[Path, ...]


def _extract_test_population_and_ap_mapping(
    geometry_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if set(geometry_test["split"].astype(str).unique()) != {"test"}:
        raise RuntimeError("Official geometry test table has an unexpected split label")

    test_rps = geometry_test[["scenario", "rp_key", "RX_x", "RX_y"]].drop_duplicates()
    rp_counts = test_rps.groupby(["scenario", "rp_key"]).size()
    if (rp_counts != 1).any():
        raise RuntimeError("An official test RP maps to inconsistent coordinates")
    test_rps = test_rps.copy()
    test_rps["split"] = "test"
    test_rps["scale_m_per_grid_unit"] = test_rps["scenario"].map(
        SCENARIO_SCALES_M_PER_GRID_UNIT
    )
    test_rps["RP_x_m"] = test_rps["RX_x"] * test_rps["scale_m_per_grid_unit"]
    test_rps["RP_y_m"] = test_rps["RX_y"] * test_rps["scale_m_per_grid_unit"]

    ap_mapping = geometry_test[["scenario", "AP_id_raw", "AP_x", "AP_y"]].drop_duplicates()
    ap_counts = ap_mapping.groupby(["scenario", "AP_id_raw"]).size()
    if (ap_counts != 1).any():
        raise RuntimeError("An official test AP maps to inconsistent coordinates")
    ap_mapping = ap_mapping.copy()
    ap_mapping["scale_m_per_grid_unit"] = ap_mapping["scenario"].map(
        SCENARIO_SCALES_M_PER_GRID_UNIT
    )
    ap_mapping["AP_x_m"] = ap_mapping["AP_x"] * ap_mapping["scale_m_per_grid_unit"]
    ap_mapping["AP_y_m"] = ap_mapping["AP_y"] * ap_mapping["scale_m_per_grid_unit"]
    return (
        test_rps.sort_values(["scenario", "rp_key"]).reset_index(drop=True),
        ap_mapping.sort_values(["scenario", "AP_id_raw"]).reset_index(drop=True),
    )


def _aggregate_measured_modality(
    raw: pd.DataFrame,
    scenario: str,
    ap_mapping: pd.DataFrame,
    expected_rp_keys: set[str],
    modality: str,
) -> pd.DataFrame:
    rtt_columns, rss_columns = _find_measurement_columns(raw.columns)
    measurement_columns = rss_columns if modality == "RSS" else rtt_columns
    x_col = next((column for column in raw.columns if str(column).strip().lower() == "x"), None)
    y_col = next((column for column in raw.columns if str(column).strip().lower() == "y"), None)
    if x_col is None or y_col is None:
        raise ValueError(f"Could not find X/Y columns for {scenario}")

    base = pd.DataFrame(
        {
            "RX_x": pd.to_numeric(raw[x_col], errors="coerce"),
            "RX_y": pd.to_numeric(raw[y_col], errors="coerce"),
        }
    )
    base["rp_key"] = _make_rp_key(scenario, base["RX_x"], base["RX_y"])
    actual_rp_keys = set(base["rp_key"].unique())
    if actual_rp_keys != expected_rp_keys:
        raise RuntimeError(
            f"{scenario}: raw/processed official test RP mismatch; "
            f"raw_only={len(actual_rp_keys - expected_rp_keys)}, "
            f"processed_only={len(expected_rp_keys - actual_rp_keys)}"
        )

    pieces: list[pd.DataFrame] = []
    for ap in ap_mapping.loc[ap_mapping["scenario"] == scenario].itertuples(index=False):
        ap_id = int(ap.AP_id_raw)
        if ap_id not in measurement_columns:
            raise KeyError(f"{scenario}: missing {modality} column for AP{ap_id}")
        values = pd.to_numeric(raw[measurement_columns[ap_id]], errors="coerce")
        if modality == "RSS":
            valid = np.isfinite(values) & (values > RSS_SENTINEL_DBM)
            converted = values
            value_column = "RSS_dBm"
        else:
            valid = valid_rtt_sentinel_mask(values)
            converted = values / 1000.0
            value_column = "RTT_m"

        rows = base.loc[valid].copy()
        rows[value_column] = converted.loc[valid].to_numpy(dtype=float)
        geometry = (
            rows.groupby(["rp_key", "RX_x", "RX_y"], as_index=False)
            .agg(**{value_column: (value_column, "mean")}, n_repeat=(value_column, "size"))
        )
        geometry.insert(0, "scenario", scenario)
        geometry["AP_id_raw"] = ap_id
        geometry["AP_x"] = float(ap.AP_x)
        geometry["AP_y"] = float(ap.AP_y)
        geometry["scale_m_per_grid_unit"] = float(ap.scale_m_per_grid_unit)
        geometry["RP_x_m"] = geometry["RX_x"] * geometry["scale_m_per_grid_unit"]
        geometry["RP_y_m"] = geometry["RX_y"] * geometry["scale_m_per_grid_unit"]
        geometry["AP_x_m"] = geometry["AP_x"] * geometry["scale_m_per_grid_unit"]
        geometry["AP_y_m"] = geometry["AP_y"] * geometry["scale_m_per_grid_unit"]
        if modality == "RTT":
            geometry["RTT_solver_valid"] = np.isfinite(geometry["RTT_m"]) & (
                geometry["RTT_m"] > 0.0
            )
        pieces.append(geometry)

    return pd.concat(pieces, ignore_index=True).sort_values(LINK_KEYS).reset_index(drop=True)


def validate_prediction_link_matching(
    predictions: pd.DataFrame, geometry_test: pd.DataFrame
) -> pd.DataFrame:
    """Validate the saved twin artifact against its measured-link provenance."""
    required = set(COORDINATE_LINK_KEYS).union(
        {"RSS_true", "RTT_true", "RSS_pred", "RTT_pred", "family", "model", "level", "seed"}
    )
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError(f"Twin prediction file is missing columns: {missing}")
    if predictions.duplicated(COORDINATE_LINK_KEYS).any():
        raise RuntimeError("Twin prediction artifact has duplicate AP-RP keys")
    expected_contract = {
        "family": {"XGBoost"},
        "model": {"XGB_WALL_CONTEXT"},
        "level": {"geometry"},
        "seed": {22},
    }
    for column, expected in expected_contract.items():
        actual = set(predictions[column].unique())
        if actual != expected:
            raise RuntimeError(f"Unexpected twin {column}: {actual}; expected {expected}")

    measured_truth = geometry_test[
        COORDINATE_LINK_KEYS + ["rp_key", "RSS_dBm", "RTT_m"]
    ]
    merged = predictions.merge(
        measured_truth,
        on=COORDINATE_LINK_KEYS,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if set(merged["_merge"].unique()) != {"both"}:
        raise RuntimeError(f"Twin/geometry link mismatch: {merged['_merge'].value_counts().to_dict()}")
    if not np.allclose(merged["RSS_true"], merged["RSS_dBm"], rtol=0.0, atol=1e-12):
        raise RuntimeError("Twin RSS truth does not match geometry_test.csv")
    if not np.allclose(merged["RTT_true"], merged["RTT_m"], rtol=0.0, atol=1e-12):
        raise RuntimeError("Twin RTT truth does not match geometry_test.csv")
    return merged.drop(columns="_merge")


def _prepare_twin_modalities(matched: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    base_columns = [
        "scenario",
        "rp_key",
        "AP_id_raw",
        "RX_x",
        "RX_y",
        "AP_x",
        "AP_y",
    ]
    base = matched[base_columns].copy()
    base["scale_m_per_grid_unit"] = base["scenario"].map(
        SCENARIO_SCALES_M_PER_GRID_UNIT
    )
    base["RP_x_m"] = base["RX_x"] * base["scale_m_per_grid_unit"]
    base["RP_y_m"] = base["RX_y"] * base["scale_m_per_grid_unit"]
    base["AP_x_m"] = base["AP_x"] * base["scale_m_per_grid_unit"]
    base["AP_y_m"] = base["AP_y"] * base["scale_m_per_grid_unit"]

    # Twin validity is evaluated independently.  No measured value is removed
    # because its paired prediction happens to be unusable.
    rss_valid = np.isfinite(matched["RSS_pred"]) & (matched["RSS_pred"] > RSS_SENTINEL_DBM)
    twin_rss = base.loc[rss_valid].copy()
    twin_rss["RSS_dBm"] = matched.loc[rss_valid, "RSS_pred"].to_numpy(dtype=float)
    twin_rss["observed_link_domain"] = True

    rtt_pred_m = pd.to_numeric(matched["RTT_pred"], errors="coerce")
    rtt_sentinel_valid = np.isfinite(rtt_pred_m) & (rtt_pred_m < RTT_SENTINEL_MM / 1000.0)
    twin_rtt = base.loc[rtt_sentinel_valid].copy()
    twin_rtt["RTT_m"] = rtt_pred_m.loc[rtt_sentinel_valid].to_numpy(dtype=float)
    twin_rtt["RTT_solver_valid"] = np.isfinite(twin_rtt["RTT_m"]) & (
        twin_rtt["RTT_m"] > 0.0
    )
    twin_rtt["observed_link_domain"] = True
    return (
        twin_rss.sort_values(LINK_KEYS).reset_index(drop=True),
        twin_rtt.sort_values(LINK_KEYS).reset_index(drop=True),
    )


def _build_link_audit(
    measured_rss: pd.DataFrame,
    measured_rtt: pd.DataFrame,
    twin_rss: pd.DataFrame,
    twin_rtt: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []
    for modality, measured, twin in [
        ("RSS", measured_rss, twin_rss),
        ("RTT", measured_rtt, twin_rtt),
    ]:
        for scenario in SCENARIO_SCALES_M_PER_GRID_UNIT:
            measured_scenario = measured.loc[measured["scenario"] == scenario]
            twin_scenario = twin.loc[twin["scenario"] == scenario]
            measured_keys = set(map(tuple, measured_scenario[LINK_KEYS].to_numpy()))
            twin_keys = set(map(tuple, twin_scenario[LINK_KEYS].to_numpy()))
            row = {
                "modality": modality,
                "scenario": scenario,
                "measured_sentinel_valid_links": len(measured_scenario),
                "twin_sentinel_valid_existing_links": len(twin_scenario),
                "common_valid_link_keys": len(measured_keys.intersection(twin_keys)),
                "measured_only_valid_link_keys": len(measured_keys - twin_keys),
                "twin_only_valid_link_keys": len(twin_keys - measured_keys),
            }
            if modality == "RTT":
                row["measured_positive_solver_links"] = int(
                    measured_scenario["RTT_solver_valid"].sum()
                )
                row["twin_positive_solver_links"] = int(
                    twin_scenario["RTT_solver_valid"].sum()
                )
            rows.append(row)
    return pd.DataFrame(rows)


def prepare_cp2_test_data(reference_repo: Path) -> CP2PreparedData:
    reference_repo = Path(reference_repo).resolve()
    geometry_path = reference_repo / GEOMETRY_TEST_RELATIVE_PATH
    prediction_path = reference_repo / PREDICTION_RELATIVE_PATH
    geometry_test = pd.read_csv(geometry_path)
    predictions = pd.read_csv(prediction_path)
    matched = validate_prediction_link_matching(predictions, geometry_test)
    test_rps, ap_mapping = _extract_test_population_and_ap_mapping(geometry_test)

    measured_rss_parts: list[pd.DataFrame] = []
    measured_rtt_parts: list[pd.DataFrame] = []
    raw_paths: list[Path] = []
    for scenario in SCENARIO_SCALES_M_PER_GRID_UNIT:
        raw_path = reference_repo / RAW_TEST_PATHS[scenario]
        raw = pd.read_csv(raw_path, low_memory=False)
        raw_paths.append(raw_path)
        expected_rps = set(test_rps.loc[test_rps["scenario"] == scenario, "rp_key"])
        measured_rss_parts.append(
            _aggregate_measured_modality(
                raw, scenario, ap_mapping, expected_rps, modality="RSS"
            )
        )
        measured_rtt_parts.append(
            _aggregate_measured_modality(
                raw, scenario, ap_mapping, expected_rps, modality="RTT"
            )
        )

    measured_rss = pd.concat(measured_rss_parts, ignore_index=True).sort_values(LINK_KEYS)
    measured_rtt = pd.concat(measured_rtt_parts, ignore_index=True).sort_values(LINK_KEYS)
    twin_rss, twin_rtt = _prepare_twin_modalities(matched)
    link_audit = _build_link_audit(measured_rss, measured_rtt, twin_rss, twin_rtt)
    return CP2PreparedData(
        measured_rss=measured_rss.reset_index(drop=True),
        measured_rtt=measured_rtt.reset_index(drop=True),
        twin_rss=twin_rss,
        twin_rtt=twin_rtt,
        test_rps=test_rps,
        link_audit=link_audit,
        input_paths=tuple(raw_paths) + (geometry_path, prediction_path),
    )

