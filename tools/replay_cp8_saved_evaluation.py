"""Reproduce the five CP8 evaluation tables from saved estimates, not new predictions.

The archive and every retained member are verified against the public registry.
No raw measurement data, fitting, new positioning, or candidate selection is used.
"""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "interface"))
from _integrity import load, target
from restore_positioning_results import read_registry, verify_one

INPUT_DIRECTORY = "ap_sensitivity_analysis/outputs/cp8_relocation_official_test/"
TABLES = (
    "test_metrics_by_condition_per_seed.csv",
    "test_metrics_model_multiseed.csv",
    "test_comparisons_per_seed.csv",
    "test_comparisons_multiseed.csv",
    "test_positioning_failures.csv",
)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--allow-saved-held-out", action="store_true")
    args = parser.parse_args()
    if not args.allow_saved_held_out:
        parser.error("Explicit acknowledgement of the already-saved held-out estimates is required.")
    dest = args.destination.resolve()
    if dest.exists() or dest == REPO or REPO in dest.parents:
        parser.error("Choose a new directory outside the release repository.")
    archives, groups = read_registry(REPO / "provenance/positioning_supplements")
    rec = archives["cp8_relocation_official_test"]
    if args.archive.name != rec["archive"]:
        parser.error(f"Use {rec['archive']}.")
    verify_one(args.archive, rec, groups[rec["archive"]])

    # The unmodified evaluation retains its original configuration, population,
    # input hashes, failure treatment and seed aggregation.
    base = REPO / "ap_sensitivity_analysis"
    root = dest / "ap_sensitivity_analysis"
    dest.mkdir()
    for subdir in ("config", "experiments", "planning", "positioning", "availability"):
        shutil.copytree(base / subdir, root / subdir,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    with zipfile.ZipFile(args.archive) as z:
        prefix = INPUT_DIRECTORY
        freeze = __import__("json").loads(z.read(prefix + "population_freeze_manifest.json"))
        for leaf in sorted(set(freeze["output_sha256"]) | {
            "population_freeze_manifest.json", "pretest_freeze_manifest.json",
        }):
            path = prefix + leaf
            out = target(dest, path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(path))
        subprocess.run(
            [sys.executable, "-B", str(root / "experiments/run_cp8_relocation_official_test_evaluation.py")],
            cwd=root, check=True,
        )
        import io
        import pandas as pd
        for leaf in TABLES:
            expected = z.read(prefix + leaf)
            output = (dest / prefix / leaf).read_bytes()
            # Exact parsed-dataframe comparison: platform line endings alone
            # do not change a table. No new numerical tolerance is introduced.
            args_read = {"float_precision": "round_trip"}
            pd.testing.assert_frame_equal(
                pd.read_csv(io.BytesIO(expected), **args_read),
                pd.read_csv(io.BytesIO(output), **args_read),
                check_exact=True,
            )
            print("Matched", leaf, hashlib.sha256(output).hexdigest())
    print("PASS: all five tables reproduced on the frozen population without changing any scientific input.")

if __name__ == "__main__":
    main()
