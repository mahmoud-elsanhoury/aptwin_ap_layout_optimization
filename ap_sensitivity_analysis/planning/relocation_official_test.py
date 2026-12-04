# ============================================================
# planning/relocation_official_test.py
# ------------------------------------------------------------
# Purpose:
# - Freeze a common official-test RP population from success flags only.
# - Compute only the prespecified positioning metrics on that frozen population.
#
# Scientific protocol:
# - Population membership precedes positioning-error calculation.
# - Failed positions remain explicit and receive no imputation or penalty.
# - Scenario-macro values give every evaluated environment equal weight.
# ============================================================

"""Scientific helpers for the final CP8 official-test evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from positioning.metrics import add_positioning_error


SEEDS = [11, 22, 33, 44, 55]
CONDITIONS = ["measured_original", "twin_origin", "frozen_relocation"]
ERROR_METRICS = ["RMSE_m", "median_error_m", "P95_error_m"]


def required_condition_seed_keys() -> list[tuple[str, int]]:
    """Return the immutable 11 estimates required for every comparison RP."""
    return [("measured_original", -1)] + [
        (condition, seed)
        for condition in ["twin_origin", "frozen_relocation"]
        for seed in SEEDS
    ]


def freeze_common_test_population(
    estimates: pd.DataFrame,
    test_rps: pd.DataFrame,
) -> pd.DataFrame:
    """Freeze RPs successful for measured and all ten model-dependent cases."""
    required = required_condition_seed_keys()
    if estimates.duplicated(["scenario", "rp_key", "condition", "seed"]).any():
        raise RuntimeError("Duplicate official-test positioning identity")
    rows: list[dict[str, Any]] = []
    for scenario, scenario_rps in test_rps.groupby("scenario", sort=True):
        available = estimates.loc[estimates["scenario"].astype(str) == str(scenario)]
        observed_keys = set(
            zip(
                available["condition"].astype(str),
                available["seed"].astype(int),
                strict=True,
            )
        )
        if observed_keys != set(required):
            raise RuntimeError(f"Official-test condition/seed set is incomplete: {scenario}")
        for rp in scenario_rps.sort_values("rp_key", kind="stable").itertuples(index=False):
            selected = available.loc[available["rp_key"].astype(str) == str(rp.rp_key)]
            keyed = {
                (str(row.condition), int(row.seed)): bool(row.success)
                for row in selected.itertuples(index=False)
            }
            if set(keyed) != set(required):
                raise RuntimeError(
                    f"Official-test RP condition set is incomplete: {scenario}/{rp.rp_key}"
                )
            n_successful = int(sum(keyed.values()))
            included = n_successful == len(required)
            rows.append(
                {
                    "scenario": str(scenario),
                    "rp_key": str(rp.rp_key),
                    "RP_x_m": float(rp.RP_x_m),
                    "RP_y_m": float(rp.RP_y_m),
                    "n_required_positioning_cases": int(len(required)),
                    "n_successful_positioning_cases": n_successful,
                    "included_in_frozen_comparison_population": included,
                    "exclusion_reason": "" if included else "at_least_one_required_case_failed",
                }
            )
    return pd.DataFrame(rows)


def condition_metrics_on_frozen_population(
    estimates: pd.DataFrame,
    frozen_population: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute prespecified errors on one immutable per-scenario RP population."""
    membership = frozen_population.loc[
        frozen_population["included_in_frozen_comparison_population"].astype(bool)
    ][["scenario", "rp_key"]]
    common_keys = {
        str(scenario): set(group["rp_key"].astype(str))
        for scenario, group in membership.groupby("scenario", sort=True)
    }
    enriched = add_positioning_error(estimates)
    metric_rows: list[dict[str, Any]] = []
    failure_frames: list[pd.DataFrame] = []
    for (scenario, condition, seed), group in enriched.groupby(
        ["scenario", "condition", "seed"], sort=True
    ):
        scenario = str(scenario)
        required_keys = common_keys.get(scenario, set())
        selected = group.loc[group["rp_key"].astype(str).isin(required_keys)].copy()
        if len(selected) != len(required_keys) or set(selected["rp_key"].astype(str)) != (
            required_keys
        ):
            raise RuntimeError("Frozen test comparison population identity changed")
        if not selected["success"].astype(bool).all():
            raise RuntimeError("A frozen common-population position is unsuccessful")
        errors = selected["positioning_error_m"].to_numpy(dtype=float)
        if len(errors) == 0 or not np.isfinite(errors).all():
            raise RuntimeError(f"No defined common-population errors: {scenario}")
        failures = group.loc[~group["success"].astype(bool)].copy()
        if not failures.empty:
            failures.insert(0, "failure_seed", int(seed))
            failures.insert(0, "failure_condition", str(condition))
            failure_frames.append(failures)
        metric_rows.append(
            {
                "scope": "scenario",
                "scenario": scenario,
                "condition": str(condition),
                "seed": int(seed),
                "n_total_test_RPs": int(len(group)),
                "n_frozen_common_RPs": int(len(errors)),
                "n_successful_full_test_RPs": int(group["success"].astype(bool).sum()),
                "n_failed_full_test_RPs": int((~group["success"].astype(bool)).sum()),
                "failure_rate_full_test": float((~group["success"].astype(bool)).mean()),
                "RMSE_m": float(np.sqrt(np.mean(errors**2))),
                "median_error_m": float(np.median(errors)),
                "P95_error_m": float(np.percentile(errors, 95)),
            }
        )
    failures = (
        pd.concat(failure_frames, ignore_index=True)
        if failure_frames
        else pd.DataFrame(
            columns=[
                "failure_condition",
                "failure_seed",
                "scenario",
                "rp_key",
                "failure_reason",
            ]
        )
    )
    return pd.DataFrame(metric_rows), failures


def comparison_changes(per_seed_metrics: pd.DataFrame) -> pd.DataFrame:
    """Compute only the three prespecified same-population comparisons."""
    rows: list[dict[str, Any]] = []
    for scenario, group in per_seed_metrics.groupby("scenario", sort=True):
        measured = group.loc[group["condition"] == "measured_original"]
        if len(measured) != 1 or int(measured["seed"].iloc[0]) != -1:
            raise RuntimeError(f"Measured original metric is not unique: {scenario}")
        measured_row = measured.iloc[0]
        for seed in SEEDS:
            origin = group.loc[
                (group["condition"] == "twin_origin")
                & (group["seed"].astype(int) == seed)
            ]
            relocated = group.loc[
                (group["condition"] == "frozen_relocation")
                & (group["seed"].astype(int) == seed)
            ]
            if len(origin) != 1 or len(relocated) != 1:
                raise RuntimeError(f"Model-seed metric is incomplete: {scenario}/seed{seed}")
            origin_row = origin.iloc[0]
            relocated_row = relocated.iloc[0]
            comparisons = [
                (
                    "frozen_relocation_minus_measured_original",
                    relocated_row,
                    measured_row,
                ),
                (
                    "frozen_relocation_minus_twin_origin",
                    relocated_row,
                    origin_row,
                ),
                (
                    "twin_origin_minus_measured_original",
                    origin_row,
                    measured_row,
                ),
            ]
            for label, left, right in comparisons:
                row: dict[str, Any] = {
                    "scope": "scenario",
                    "scenario": str(scenario),
                    "comparison": label,
                    "seed": int(seed),
                }
                for metric in ERROR_METRICS:
                    row[f"delta_{metric}"] = float(left[metric] - right[metric])
                rows.append(row)
    return pd.DataFrame(rows)


def scenario_macro_metrics(per_seed_metrics: pd.DataFrame) -> pd.DataFrame:
    """Average scenario metrics equally for each frozen condition/seed."""
    rows: list[dict[str, Any]] = []
    for (condition, seed), group in per_seed_metrics.groupby(
        ["condition", "seed"], sort=True
    ):
        if group["scenario"].nunique() != 5:
            raise RuntimeError("Scenario-macro metric requires all five environments")
        rows.append(
            {
                "scope": "scenario_macro",
                "scenario": "ALL",
                "condition": str(condition),
                "seed": int(seed),
                "n_scenarios": 5,
                "n_total_test_RPs": int(group["n_total_test_RPs"].sum()),
                "n_frozen_common_RPs": int(group["n_frozen_common_RPs"].sum()),
                "n_successful_full_test_RPs": int(
                    group["n_successful_full_test_RPs"].sum()
                ),
                "n_failed_full_test_RPs": int(group["n_failed_full_test_RPs"].sum()),
                "failure_rate_full_test": float(group["failure_rate_full_test"].mean()),
                "RMSE_m": float(group["RMSE_m"].mean()),
                "median_error_m": float(group["median_error_m"].mean()),
                "P95_error_m": float(group["P95_error_m"].mean()),
            }
        )
    return pd.DataFrame(rows)


def aggregate_fixed_model_seeds(
    per_seed: pd.DataFrame,
    *,
    group_columns: list[str],
    value_columns: list[str],
) -> pd.DataFrame:
    """Report mean/sample-SD across all five model repetitions without selection."""
    rows: list[dict[str, Any]] = []
    grouped = per_seed.groupby(group_columns, sort=True, dropna=False)
    for keys, group in grouped:
        keys = keys if isinstance(keys, tuple) else (keys,)
        seeds = sorted(group["seed"].astype(int).tolist())
        if seeds != SEEDS:
            raise RuntimeError(f"Fixed model seeds are incomplete: {dict(zip(group_columns, keys))}")
        row = dict(zip(group_columns, keys, strict=True))
        row["n_fixed_model_seeds"] = 5
        for column in value_columns:
            values = group[column].to_numpy(dtype=float)
            row[f"{column}_mean"] = float(np.mean(values))
            row[f"{column}_sample_std"] = float(np.std(values, ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)
