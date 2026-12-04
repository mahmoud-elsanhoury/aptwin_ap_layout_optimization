# ============================================================
# scripts/verify_analysis_files.py
# ------------------------------------------------------------
# Purpose:
# - Verify the lean release has no hidden development dependency for FAST use.
# - Detect private paths, changed hashes, raw data, caches, or heavy artifacts.
# ============================================================

"""Audit the assembled AP-Twin public reproducibility release."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re

import pandas as pd


PRIVATE_PATTERNS = [
    re.compile(r'(?:[A-Z]:[\\\\/]+(?:Users|Documents and Settings)[\\\\/]+)', re.IGNORECASE),
    re.compile(r'/(?:home|scratch|projappl|Users)/[A-Za-z0-9._-]+', re.IGNORECASE),
    re.compile(r'\\bproject_[0-9]{5,}\\b', re.IGNORECASE),
]
TEXT_SUFFIXES = {".py", ".md", ".txt", ".csv", ".json", ".tex", ".yaml", ".yml"}
MAX_RELEASE_FILE_BYTES = 5 * 1024 * 1024


def sha256(path: Path) -> str:
    """Return a file digest."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(release_root: Path) -> None:
    """Raise on any release-integrity or privacy failure."""

    release_root = release_root.resolve()
    file_manifest_path = release_root / "file_index.csv"
    if not file_manifest_path.is_file():
        raise FileNotFoundError("file_index.csv is missing")
    manifest = pd.read_csv(file_manifest_path)
    required = {"release_path", "role", "original_source", "sha256", "bytes"}
    if required - set(manifest.columns):
        raise ValueError("file_index.csv has an incomplete schema")
    if manifest["release_path"].duplicated().any():
        raise ValueError("file_index.csv contains duplicate paths")

    for row in manifest.itertuples(index=False):
        path = release_root / row.release_path
        if not path.is_file():
            raise FileNotFoundError(f"Manifest file is missing: {row.release_path}")
        if path.stat().st_size != int(row.bytes) or sha256(path) != row.sha256:
            raise RuntimeError(f"Released file changed: {row.release_path}")
        if path.stat().st_size > MAX_RELEASE_FILE_BYTES:
            raise RuntimeError(f"Unexpected heavy artifact: {row.release_path}")
        if path.suffix.lower() in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="replace")
            for pattern in PRIVATE_PATTERNS:
                if pattern.search(text):
                    raise RuntimeError(
                        f"Private or machine-specific path in {row.release_path}"
                    )

    forbidden_names = {"__pycache__", ".pytest_cache", "shards", "logs", "models"}
    for path in release_root.rglob("*"):
        if path.name in forbidden_names or path.suffix.lower() == ".pyc":
            raise RuntimeError(f"Excluded artifact present: {path.relative_to(release_root)}")
        if path.is_file() and re.match(r"database_.*_(train|test)\.csv$", path.name):
            raise RuntimeError(f"Raw third-party data present: {path.relative_to(release_root)}")

    asset_manifest = pd.read_csv(release_root / "paper/figure_table_index.csv")
    expected = {("figure", "pdf"): 8, ("figure", "png"): 8, ("table", "csv"): 5, ("table", "tex"): 5}
    for (kind, fmt), count in expected.items():
        actual = len(asset_manifest[(asset_manifest["asset_type"] == kind) & (asset_manifest["format"] == fmt)])
        if actual != count:
            raise RuntimeError(f"Expected {count} {kind} {fmt} assets; found {actual}")
    for row in asset_manifest.itertuples(index=False):
        path = release_root / "paper" / row.output_path
        if not path.is_file() or sha256(path) != row.sha256:
            raise RuntimeError(f"Publication asset hash mismatch: {row.output_path}")

    print(
        f"[release-audit] PASS: {len(manifest)} files, "
        f"{manifest['bytes'].sum() / (1024 * 1024):.2f} MiB (manifest excluded).",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    """Locate the release in either development or released form."""

    script_dir = Path(__file__).resolve().parent
    if script_dir.name == "scripts":
        default_root = script_dir.parent
    else:
        default_root = script_dir.parents[1] / "public_release"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, default=default_root)
    return parser.parse_args()


if __name__ == "__main__":
    audit(parse_args().release_root)
