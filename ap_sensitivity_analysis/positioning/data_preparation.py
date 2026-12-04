# ============================================================
# positioning/data_preparation.py
# ------------------------------------------------------------
# Purpose:
# - Build independent RSS and RTT geometry tables in physical metres.
#
# Scientific protocol:
# - Read measured training-side data and verified validation membership only.
# - Preserve legacy grid coordinates and original sentinel rules.
# - Reject official test and AP-Twin prediction paths.
# ============================================================

"""Build modality-specific geometry tables from measured training-side data.

Only raw ``*_train.csv`` files and the existing geometry train/validation RP
memberships are read.  The loader deliberately has no path for official test
data or AP-Twin predictions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


RSS_SENTINEL_DBM = -200.0
RTT_SENTINEL_MM = 100000.0

SCENARIO_SCALES_M_PER_GRID_UNIT = {
    "building": 0.600,
    "office": 0.455,
    "apartment": 0.480,
    "lecture_theatre": 0.600,
    "corridor": 0.600,
    "office2": 0.600,
}

RAW_TRAIN_PATHS = {
    "apartment": Path("data/first_batch/database_apartment_train.csv"),
    "building": Path("data/first_batch/database_building_train.csv"),
    "office": Path("data/first_batch/database_office_train.csv"),
    "corridor": Path("data/second_batch/database_corridor_train.csv"),
    "lecture_theatre": Path("data/second_batch/database_lecture_theatre_train.csv"),
    "office2": Path("data/second_batch/database_office2_train.csv"),
}


@dataclass(frozen=True)
class PreparedData:
    rss_train: pd.DataFrame
    rss_val: pd.DataFrame
    rtt_train: pd.DataFrame
    rtt_val: pd.DataFrame
    train_rps: pd.DataFrame
    val_rps: pd.DataFrame
    input_paths: tuple[Path, ...]


def grid_to_metres(values, scenario: str):
    """Convert scalar or array-like grid coordinates to physical metres."""
    if scenario not in SCENARIO_SCALES_M_PER_GRID_UNIT:
        raise KeyError(f"No approved coordinate scale for scenario: {scenario}")
    return np.asarray(values, dtype=float) * SCENARIO_SCALES_M_PER_GRID_UNIT[scenario]


def valid_rtt_sentinel_mask(values) -> np.ndarray:
    """Apply only the preserved AP-Twin RTT sentinel rule in raw millimetres."""
    values = np.asarray(values, dtype=float)
    return np.isfinite(values) & (values < RTT_SENTINEL_MM)


def _ensure_allowed_input(path: Path) -> Path:
    """Reject accidental reads outside the CP1 measured train/validation scope."""
    path = Path(path).resolve()
    lower_parts = [part.lower() for part in path.parts]
    if "predictions" in lower_parts or "test" in path.name.lower():
        raise RuntimeError(f"CP1 forbids this input path: {path}")
    return path


def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(_ensure_allowed_input(path), **kwargs)


def _make_rp_key(scenario: str, x: pd.Series, y: pd.Series) -> pd.Series:
    return (
        scenario
        + "_"
        + pd.to_numeric(x).round(4).astype(str)
        + "_"
        + pd.to_numeric(y).round(4).astype(str)
    )


def _find_measurement_columns(columns) -> tuple[dict[int, str], dict[int, str]]:
    rtt: dict[int, str] = {}
    rss: dict[int, str] = {}
    rtt_pattern = re.compile(r"AP\s*(\d+)\s*RTT", re.IGNORECASE)
    rss_pattern = re.compile(r"AP\s*(\d+)\s*RSS", re.IGNORECASE)
    for column in columns:
        text = str(column).strip()
        rtt_match = rtt_pattern.search(text)
        rss_match = rss_pattern.search(text)
        if rtt_match:
            rtt[int(rtt_match.group(1))] = column
        if rss_match:
            rss[int(rss_match.group(1))] = column
    return rtt, rss


def _load_split_tables(reference_repo: Path) -> tuple[pd.DataFrame, pd.DataFrame, tuple[Path, Path]]:
    feature_dir = Path(reference_repo) / "output_csvs" / "processed_features"
    train_path = feature_dir / "geometry_train.csv"
    val_path = feature_dir / "geometry_val.csv"
    columns = ["scenario", "rp_key", "AP_id_raw", "RX_x", "RX_y", "AP_x", "AP_y"]
    train = _read_csv(train_path, usecols=columns)
    val = _read_csv(val_path, usecols=columns)
    return train, val, (_ensure_allowed_input(train_path), _ensure_allowed_input(val_path))


def _extract_rps(split_frame: pd.DataFrame, split: str) -> pd.DataFrame:
    out = split_frame[["scenario", "rp_key", "RX_x", "RX_y"]].drop_duplicates().copy()
    duplicated = out.duplicated(["scenario", "rp_key"], keep=False)
    if duplicated.any():
        raise RuntimeError(f"Inconsistent RP coordinates within {split} split")
    out["split"] = split
    out["scale_m_per_grid_unit"] = out["scenario"].map(SCENARIO_SCALES_M_PER_GRID_UNIT)
    if out["scale_m_per_grid_unit"].isna().any():
        missing = sorted(out.loc[out["scale_m_per_grid_unit"].isna(), "scenario"].unique())
        raise KeyError(f"Missing coordinate scales for {missing}")
    out["RP_x_m"] = out["RX_x"] * out["scale_m_per_grid_unit"]
    out["RP_y_m"] = out["RX_y"] * out["scale_m_per_grid_unit"]
    return out.sort_values(["scenario", "rp_key"]).reset_index(drop=True)


def _extract_ap_mapping(train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    mapping = pd.concat([train, val], ignore_index=True)[
        ["scenario", "AP_id_raw", "AP_x", "AP_y"]
    ].drop_duplicates()
    counts = mapping.groupby(["scenario", "AP_id_raw"]).size()
    if (counts != 1).any():
        raise RuntimeError("An AP ID maps to more than one coordinate")
    mapping["scale_m_per_grid_unit"] = mapping["scenario"].map(
        SCENARIO_SCALES_M_PER_GRID_UNIT
    )
    mapping["AP_x_m"] = mapping["AP_x"] * mapping["scale_m_per_grid_unit"]
    mapping["AP_y_m"] = mapping["AP_y"] * mapping["scale_m_per_grid_unit"]
    return mapping.sort_values(["scenario", "AP_id_raw"]).reset_index(drop=True)


def _aggregate_modality(
    raw: pd.DataFrame,
    scenario: str,
    ap_mapping: pd.DataFrame,
    split_lookup: dict[str, str],
    modality: str,
) -> pd.DataFrame:
    rtt_columns, rss_columns = _find_measurement_columns(raw.columns)
    measurement_columns = rss_columns if modality == "RSS" else rtt_columns
    x_col = next((c for c in raw.columns if str(c).strip().lower() == "x"), None)
    y_col = next((c for c in raw.columns if str(c).strip().lower() == "y"), None)
    if x_col is None or y_col is None:
        raise ValueError(f"Could not find X/Y columns for {scenario}")

    base = pd.DataFrame(
        {
            "RX_x": pd.to_numeric(raw[x_col], errors="coerce"),
            "RX_y": pd.to_numeric(raw[y_col], errors="coerce"),
        }
    )
    base["rp_key"] = _make_rp_key(scenario, base["RX_x"], base["RX_y"])

    raw_rps = set(base["rp_key"].unique())
    unassigned = sorted(raw_rps.difference(split_lookup))
    if unassigned:
        raise RuntimeError(
            f"{scenario}: {len(unassigned)} measured training RPs are absent from "
            "the verified train/validation membership"
        )

    pieces: list[pd.DataFrame] = []
    scenario_aps = ap_mapping.loc[ap_mapping["scenario"] == scenario]
    for ap in scenario_aps.itertuples(index=False):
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

        link_rows = base.loc[valid].copy()
        link_rows[value_column] = converted.loc[valid].to_numpy(dtype=float)
        grouped = (
            link_rows.groupby(["rp_key", "RX_x", "RX_y"], as_index=False)
            .agg(**{value_column: (value_column, "mean")}, n_repeat=(value_column, "size"))
        )
        grouped.insert(0, "scenario", scenario)
        grouped["AP_id_raw"] = ap_id
        grouped["AP_x"] = float(ap.AP_x)
        grouped["AP_y"] = float(ap.AP_y)
        grouped["split"] = grouped["rp_key"].map(split_lookup)
        grouped["scale_m_per_grid_unit"] = float(ap.scale_m_per_grid_unit)
        grouped["RP_x_m"] = grouped["RX_x"] * grouped["scale_m_per_grid_unit"]
        grouped["RP_y_m"] = grouped["RX_y"] * grouped["scale_m_per_grid_unit"]
        grouped["AP_x_m"] = grouped["AP_x"] * grouped["scale_m_per_grid_unit"]
        grouped["AP_y_m"] = grouped["AP_y"] * grouped["scale_m_per_grid_unit"]
        if modality == "RTT":
            grouped["RTT_solver_valid"] = np.isfinite(grouped["RTT_m"]) & (
                grouped["RTT_m"] > 0.0
            )
        pieces.append(grouped)

    if not pieces:
        raise RuntimeError(f"No {modality} geometry rows built for {scenario}")
    return pd.concat(pieces, ignore_index=True)


def prepare_measured_geometry(reference_repo: Path) -> PreparedData:
    """Prepare independent RSS and RTT geometry inputs without test access."""
    reference_repo = Path(reference_repo).resolve()
    split_train, split_val, split_paths = _load_split_tables(reference_repo)
    train_rps = _extract_rps(split_train, "train")
    val_rps = _extract_rps(split_val, "validation")

    overlap = set(train_rps["rp_key"]).intersection(val_rps["rp_key"])
    if overlap:
        raise RuntimeError(f"RP leakage between measured train and validation: {len(overlap)}")

    ap_mapping = _extract_ap_mapping(split_train, split_val)
    split_lookup = {
        **{key: "train" for key in train_rps["rp_key"]},
        **{key: "validation" for key in val_rps["rp_key"]},
    }

    rss_parts: list[pd.DataFrame] = []
    rtt_parts: list[pd.DataFrame] = []
    raw_paths: list[Path] = []
    for scenario in SCENARIO_SCALES_M_PER_GRID_UNIT:
        raw_path = _ensure_allowed_input(reference_repo / RAW_TRAIN_PATHS[scenario])
        raw = _read_csv(raw_path, low_memory=False)
        raw_paths.append(raw_path)
        rss_parts.append(
            _aggregate_modality(raw, scenario, ap_mapping, split_lookup, modality="RSS")
        )
        rtt_parts.append(
            _aggregate_modality(raw, scenario, ap_mapping, split_lookup, modality="RTT")
        )

    rss = pd.concat(rss_parts, ignore_index=True)
    rtt = pd.concat(rtt_parts, ignore_index=True)
    sort_columns = ["scenario", "rp_key", "AP_id_raw"]
    rss = rss.sort_values(sort_columns).reset_index(drop=True)
    rtt = rtt.sort_values(sort_columns).reset_index(drop=True)

    return PreparedData(
        rss_train=rss.loc[rss["split"] == "train"].reset_index(drop=True),
        rss_val=rss.loc[rss["split"] == "validation"].reset_index(drop=True),
        rtt_train=rtt.loc[rtt["split"] == "train"].reset_index(drop=True),
        rtt_val=rtt.loc[rtt["split"] == "validation"].reset_index(drop=True),
        train_rps=train_rps,
        val_rps=val_rps,
        input_paths=tuple(raw_paths) + split_paths,
    )
