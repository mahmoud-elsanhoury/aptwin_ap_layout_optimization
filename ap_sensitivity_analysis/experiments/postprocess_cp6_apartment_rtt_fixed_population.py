# ============================================================
# experiments/postprocess_cp6_apartment_rtt_fixed_population.py
# ------------------------------------------------------------
# Purpose:
# - Correct the CP6 Apartment RTT cross-AP ranking comparison by evaluating
#   every AP contribution on one seed-specific successful-RP population.
#
# Scientific protocol:
# - Read only the saved CP6 validation positioning estimates.
# - For each fixed seed, intersect A/B/C successes across every Apartment AP.
# - Recompute only contribution and ranking quantities on that fixed population.
# - Preserve all original CP6 outputs and all positioning failures.
# ============================================================

"""Post-process the CP6 Apartment RTT ranking on a fixed RP population."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "outputs" / "cp6" / "positioning_estimates_per_seed.csv"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "outputs" / "cp6" / "apartment_rtt_fixed_population"
)
SCENARIO = "apartment"
BRANCH = "RTT"
CONDITIONS = ["A_removed", "B_measured", "C_twin"]
SEEDS = [11, 22, 33, 44, 55]


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 digest for provenance."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path: Path, payload: dict[str, Any]) -> None:
    """Save deterministic human-readable JSON."""
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def ensure_cp6_validation_input(path: Path) -> Path:
    """Reject official-test, prediction, or non-CP6 estimate inputs."""
    resolved = Path(path).resolve()
    expected = DEFAULT_INPUT.resolve()
    lower_parts = [part.lower() for part in resolved.parts]
    if resolved != expected:
        raise RuntimeError(f"Expected the saved CP6 estimate table: {expected}")
    if "predictions" in lower_parts or "test" in resolved.name.lower():
        raise RuntimeError(f"Forbidden post-processing input: {resolved}")
    return resolved


def validate_and_select_apartment_rtt(estimates: pd.DataFrame) -> pd.DataFrame:
    """Validate the saved schema and select only the specified correction scope."""
    required = [
        "scenario",
        "heldout_AP_id",
        "seed",
        "branch",
        "condition",
        "rp_key",
        "success",
        "positioning_error_m",
    ]
    missing = [column for column in required if column not in estimates.columns]
    if missing:
        raise ValueError(f"Saved CP6 estimates are missing columns: {missing}")

    selected = estimates.loc[
        (estimates["scenario"] == SCENARIO) & (estimates["branch"] == BRANCH),
        required,
    ].copy()
    if selected.empty:
        raise RuntimeError("Saved CP6 estimates contain no Apartment RTT rows")
    selected["heldout_AP_id"] = selected["heldout_AP_id"].astype(int)
    selected["seed"] = selected["seed"].astype(int)
    if not pd.api.types.is_bool_dtype(selected["success"]):
        normalized_success = selected["success"].astype(str).str.strip().str.lower()
        if not normalized_success.isin({"true", "false"}).all():
            raise RuntimeError("Saved Apartment RTT success values are not Boolean")
        selected["success"] = normalized_success.map({"true": True, "false": False})

    if sorted(selected["seed"].unique().tolist()) != SEEDS:
        raise RuntimeError("Saved Apartment RTT estimates do not contain all fixed seeds")
    if sorted(selected["condition"].unique().tolist()) != sorted(CONDITIONS):
        raise RuntimeError("Saved Apartment RTT estimates have an unexpected condition set")
    key_columns = ["seed", "heldout_AP_id", "condition", "rp_key"]
    if selected.duplicated(key_columns).any():
        raise RuntimeError("Duplicate Apartment RTT AP/seed/condition/RP identity")

    ap_inventory: list[int] | None = None
    rp_inventory: set[str] | None = None
    for seed, seed_frame in selected.groupby("seed", sort=True):
        aps = sorted(seed_frame["heldout_AP_id"].unique().tolist())
        rps = set(seed_frame["rp_key"])
        if ap_inventory is None:
            ap_inventory = aps
            rp_inventory = rps
        if aps != ap_inventory:
            raise RuntimeError(f"Apartment AP inventory differs for seed {seed}")
        if rps != rp_inventory:
            raise RuntimeError(f"Apartment RP inventory differs for seed {seed}")
        expected_rows = len(aps) * len(CONDITIONS) * len(rps)
        if len(seed_frame) != expected_rows:
            raise RuntimeError(f"Incomplete Apartment RTT estimate grid for seed {seed}")

    successful = selected.loc[selected["success"], "positioning_error_m"]
    if not np.isfinite(successful.to_numpy(dtype=float)).all():
        raise RuntimeError("A successful Apartment RTT estimate has nonfinite error")
    if (successful < 0.0).any():
        raise RuntimeError("A successful Apartment RTT estimate has negative error")
    return selected.sort_values(key_columns).reset_index(drop=True)


def fixed_population_membership(seed_frame: pd.DataFrame) -> pd.DataFrame:
    """Record the all-AP/all-condition success intersection for one seed."""
    aps = sorted(seed_frame["heldout_AP_id"].unique().tolist())
    required_successes = len(aps) * len(CONDITIONS)
    rows: list[dict[str, Any]] = []
    for rp_key, rp_frame in seed_frame.groupby("rp_key", sort=True):
        success_count = int(rp_frame["success"].sum())
        failures = rp_frame.loc[~rp_frame["success"]].sort_values(
            ["heldout_AP_id", "condition"]
        )
        failure_cases = ";".join(
            f"AP{int(row.heldout_AP_id)}:{row.condition}"
            for row in failures.itertuples(index=False)
        )
        rows.append(
            {
                "scenario": SCENARIO,
                "branch": BRANCH,
                "seed": int(seed_frame["seed"].iloc[0]),
                "rp_key": str(rp_key),
                "n_successful_AP_condition_cases": success_count,
                "n_required_AP_condition_cases": required_successes,
                "included_in_fixed_population": success_count == required_successes,
                "failure_cases": failure_cases,
            }
        )
    return pd.DataFrame(rows)


def rmse(values: pd.Series) -> float:
    """Compute RMSE from finite metre-valued positioning errors."""
    errors = values.to_numpy(dtype=float)
    if not len(errors) or not np.isfinite(errors).all():
        return np.nan
    return float(np.sqrt(np.mean(errors**2)))


def compute_seed_contributions(
    seed_frame: pd.DataFrame,
    membership: pd.DataFrame,
) -> pd.DataFrame:
    """Compute every AP contribution on the same fixed RP population."""
    common_rps = set(
        membership.loc[membership["included_in_fixed_population"], "rp_key"]
    )
    rows: list[dict[str, Any]] = []
    for ap_id, ap_frame in seed_frame.groupby("heldout_AP_id", sort=True):
        full_success = {
            condition: int(
                ap_frame.loc[ap_frame["condition"] == condition, "success"].sum()
            )
            for condition in CONDITIONS
        }
        ap_specific_common = set.intersection(
            *[
                set(
                    ap_frame.loc[
                        (ap_frame["condition"] == condition) & ap_frame["success"],
                        "rp_key",
                    ]
                )
                for condition in CONDITIONS
            ]
        )
        condition_rmse: dict[str, float] = {}
        for condition in CONDITIONS:
            condition_rows = ap_frame.loc[
                (ap_frame["condition"] == condition)
                & ap_frame["rp_key"].isin(common_rps)
            ]
            if len(condition_rows) != len(common_rps):
                raise RuntimeError(
                    f"Incomplete fixed population for AP{ap_id}/{condition}"
                )
            if not condition_rows["success"].all():
                raise RuntimeError(
                    f"Failed estimate entered fixed population for AP{ap_id}/{condition}"
                )
            condition_rmse[condition] = rmse(condition_rows["positioning_error_m"])

        n_total = int(ap_frame["rp_key"].nunique())
        status = "defined" if common_rps else "unavailable_no_global_common_rps"
        s_measured = (
            condition_rmse["A_removed"] - condition_rmse["B_measured"]
            if common_rps
            else np.nan
        )
        s_twin = (
            condition_rmse["A_removed"] - condition_rmse["C_twin"]
            if common_rps
            else np.nan
        )
        rows.append(
            {
                "scenario": SCENARIO,
                "branch": BRANCH,
                "seed": int(seed_frame["seed"].iloc[0]),
                "heldout_AP_id": int(ap_id),
                "n_total_scenario_rps": n_total,
                "n_success_A_removed": full_success["A_removed"],
                "n_success_B_measured": full_success["B_measured"],
                "n_success_C_twin": full_success["C_twin"],
                "n_failed_A_removed": n_total - full_success["A_removed"],
                "n_failed_B_measured": n_total - full_success["B_measured"],
                "n_failed_C_twin": n_total - full_success["C_twin"],
                "n_AP_specific_common_successful_rps": len(ap_specific_common),
                "n_fixed_population_rps": len(common_rps),
                "RMSE_A_removed_m": condition_rmse["A_removed"],
                "RMSE_B_measured_m": condition_rmse["B_measured"],
                "RMSE_C_twin_m": condition_rmse["C_twin"],
                "S_measured_m": s_measured,
                "S_twin_m": s_twin,
                "contribution_error_m": s_twin - s_measured,
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def add_ranks_and_spearman(
    contributions: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rank AP contributions and compute Spearman only when defined."""
    ranked = contributions.copy()
    eligible = (
        (ranked["status"] == "defined")
        & np.isfinite(ranked["S_measured_m"])
        & np.isfinite(ranked["S_twin_m"])
    )
    ranked["ranking_eligible"] = eligible
    ranked["measured_contribution_rank"] = np.nan
    ranked["twin_contribution_rank"] = np.nan
    ranked.loc[eligible, "measured_contribution_rank"] = ranked.loc[
        eligible, "S_measured_m"
    ].rank(method="average", ascending=False)
    ranked.loc[eligible, "twin_contribution_rank"] = ranked.loc[
        eligible, "S_twin_m"
    ].rank(method="average", ascending=False)

    measured = ranked.loc[eligible, "S_measured_m"].to_numpy(dtype=float)
    twin = ranked.loc[eligible, "S_twin_m"].to_numpy(dtype=float)
    if len(measured) < 2:
        rho = np.nan
        status = "undefined_insufficient_APs"
    elif np.all(measured == measured[0]) or np.all(twin == twin[0]):
        rho = np.nan
        status = "undefined_constant_contribution"
    else:
        rho = float(spearmanr(measured, twin).statistic)
        status = "defined" if np.isfinite(rho) else "undefined_nonfinite"
    summary = {
        "scenario": SCENARIO,
        "branch": BRANCH,
        "seed": int(ranked["seed"].iloc[0]),
        "population_rule": "same_RPs_successful_for_A_B_C_for_every_Apartment_AP",
        "n_fixed_population_rps": int(ranked["n_fixed_population_rps"].iloc[0]),
        "n_APs_total": int(len(ranked)),
        "n_APs_used": int(eligible.sum()),
        "spearman_rho": rho,
        "status": status,
    }
    return ranked, summary


def aggregate_seed_rankings(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Apply the frozen CP6 mean and sample-SD reporting convention."""
    defined = per_seed.loc[
        (per_seed["status"] == "defined") & np.isfinite(per_seed["spearman_rho"])
    ]
    values = defined["spearman_rho"].to_numpy(dtype=float)
    row = {
        "scenario": SCENARIO,
        "branch": BRANCH,
        "population_rule": "same_RPs_successful_for_A_B_C_for_every_Apartment_AP",
        "n_seeds_total": int(per_seed["seed"].nunique()),
        "n_seeds_defined": int(defined["seed"].nunique()),
        "spearman_rho_mean": float(values.mean()) if len(values) else np.nan,
        "spearman_rho_std": (
            float(values.std(ddof=1))
            if len(values) > 1
            else (0.0 if len(values) else np.nan)
        ),
        "n_fixed_population_rps_min": int(per_seed["n_fixed_population_rps"].min()),
        "n_fixed_population_rps_max": int(per_seed["n_fixed_population_rps"].max()),
        "n_APs_used_min": int(per_seed["n_APs_used"].min()),
        "n_APs_used_max": int(per_seed["n_APs_used"].max()),
        "status": "defined" if len(values) else "undefined",
    }
    return pd.DataFrame([row])


def compute_correction(
    estimates: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute membership, corrected contributions, and rank summaries."""
    selected = validate_and_select_apartment_rtt(estimates)
    membership_frames: list[pd.DataFrame] = []
    contribution_frames: list[pd.DataFrame] = []
    ranking_rows: list[dict[str, Any]] = []
    for seed, seed_frame in selected.groupby("seed", sort=True):
        membership = fixed_population_membership(seed_frame)
        contributions = compute_seed_contributions(seed_frame, membership)
        ranked, ranking = add_ranks_and_spearman(contributions)
        membership_frames.append(membership)
        contribution_frames.append(ranked)
        ranking_rows.append(ranking)
        print(
            f"[cp6_fixed_population] seed={seed} | "
            f"fixed_RPs={ranking['n_fixed_population_rps']} | "
            f"Spearman={ranking['spearman_rho']}",
            flush=True,
        )
    memberships = pd.concat(membership_frames, ignore_index=True)
    contributions = pd.concat(contribution_frames, ignore_index=True)
    per_seed = pd.DataFrame(ranking_rows)
    aggregate = aggregate_seed_rankings(per_seed)
    return memberships, contributions, per_seed, aggregate


def run(input_path: Path, output_dir: Path) -> None:
    """Run the saved-output-only CP6 correction and write minimal artifacts."""
    started_utc = datetime.now(timezone.utc).isoformat()
    input_path = ensure_cp6_validation_input(input_path)
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Correction output already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    estimates = pd.read_csv(input_path, low_memory=False)
    memberships, contributions, per_seed, aggregate = compute_correction(estimates)
    outputs = {
        "fixed_population_membership_per_seed.csv": memberships,
        "contributions_and_ranks_per_seed.csv": contributions,
        "ranking_fidelity_per_seed.csv": per_seed,
        "ranking_fidelity_multiseed.csv": aggregate,
    }
    output_hashes: dict[str, str] = {}
    output_rows: dict[str, int] = {}
    for filename, frame in outputs.items():
        path = output_dir / filename
        frame.to_csv(path, index=False)
        output_hashes[filename] = sha256_file(path)
        output_rows[filename] = int(len(frame))

    manifest = {
        "checkpoint": 6,
        "operation": "Apartment_RTT_fixed_population_ranking_correction",
        "status": "complete",
        "started_utc": started_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "input_path": str(input_path.relative_to(PROJECT_ROOT)),
        "input_sha256": sha256_file(input_path),
        "implementation_path": str(Path(__file__).resolve().relative_to(PROJECT_ROOT)),
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
        "scenario": SCENARIO,
        "branch": BRANCH,
        "seeds": SEEDS,
        "population_rule": "same_RPs_successful_for_A_B_C_for_every_Apartment_AP",
        "original_CP6_outputs_overwritten": False,
        "models_retrained": False,
        "official_test_artifacts_accessed": False,
        "output_rows": output_rows,
        "output_sha256": output_hashes,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "command": " ".join(sys.argv),
    }
    save_json(output_dir / "run_manifest.json", manifest)
    print(f"[cp6_fixed_population] Saved: {output_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run(Path(arguments.input), Path(arguments.output_dir))
