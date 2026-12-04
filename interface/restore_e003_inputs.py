"""Verify or restore the public E003 supplement into a separate exact-source workspace."""
import argparse
import csv
import hashlib
import shutil
import tarfile
from pathlib import Path, PurePosixPath

from _integrity import REPO, load, require_hash, target, workspace

KINDS = {"layout-search": "development", "held-out": "official-test",
         "development": "development", "official-test": "official-test"}

def allowed(name, kind):
    if kind == "official-test":
        return name.startswith("e003_final_test/cache/") or (
            name.startswith("NOT_IN_DEVELOPMENT_RUNPACK/data/") and name.endswith("_test.csv"))
    return (name.startswith(("e003_outputs/cache/", "e003_outputs/campaign/",
                             "e003_work/data_bundle/inputs/upstream_snapshot/")) or
            (name.startswith("e003_outputs/results/") and name.endswith("/oracle_requests.jsonl")))

def relative(name):
    p = PurePosixPath(name)
    return (bool(p.parts) and not p.is_absolute() and ".." not in p.parts
            and "\\" not in name and ":" not in name and p.as_posix() == name)

def read_member_map(archive, kind, expected_count):
    p = REPO / "provenance" / "input_file_index.csv"
    with p.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["archive"] == archive]
    if len(rows) != expected_count:
        raise ValueError("Unexpected archived member count in registry")
    seen, seen_replay = set(), set()
    for r in rows:
        a, b = r["path"], r["replay_path"]
        if (not relative(a) or not relative(b) or not allowed(b, kind)
                or a.casefold() in seen or b.casefold() in seen_replay):
            raise ValueError("Unexpected archive/replay path mapping")
        seen.add(a.casefold())
        seen_replay.add(b.casefold())
    return {r["path"]: r for r in rows}

def restore(archive, root, kind, expected, records, verify_only=False):
    require_hash(archive, expected)
    seen = set()
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = member.name
            if not member.isfile() or name in seen or name not in records:
                raise ValueError(f"Unexpected archive member: {name}")
            row = records[name]
            if member.size != int(row["bytes"]):
                raise ValueError(f"Archived size mismatch: {name}")
            seen.add(name)
            with tar.extractfile(member) as f:
                h = hashlib.file_digest(f, "sha256").hexdigest()
            if h != row["sha256"]:
                raise ValueError(f"Archived checksum mismatch: {name}")
            p = target(root, row["replay_path"])
            if p.exists():
                require_hash(p, h)
    if seen != set(records):
        raise ValueError("Missing or unexpected archive members")
    if not verify_only:
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                row = records[member.name]
                p = target(root, row["replay_path"])
                if not p.exists():
                    p.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as src, p.open("xb") as dst:
                        shutil.copyfileobj(src, dst, 1024 * 1024)
                require_hash(p, row["sha256"])
    print(f"PASS: {len(seen)} members; " + ("verification only" if verify_only else "restored"))

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=KINDS)
    ap.add_argument("archive", type=Path)
    ap.add_argument("workspace", type=Path, help="Separate copy of the exact E003 source workspace")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--allow-held-out", "--allow-official-test", dest="allow_held_out",
                    action="store_true", help="Confirm evaluation after layout selection")
    args = ap.parse_args()
    kind = KINDS[args.kind]
    if kind == "official-test" and not args.allow_held_out:
        ap.error("Held-out evaluation inputs require --allow-held-out.")
    root = workspace(args.workspace, allow_public=True)
    public = (root / 'e003_layout_optimization.ipynb').is_file()
    m = load(REPO / "provenance" / "e003_replay_requirements.json")
    if kind == "official-test":
        frozen = "e003_final_test/FROZEN_LAYOUTS_BEFORE_TEST.json"
        selected = 'e003_held_out_results/selected_layouts.json' if public and not (root / frozen).is_file() else frozen
        require_hash(target(root, selected), m["original_files"][frozen])
    info = m["supplements"][kind]
    if args.archive.name != info["archive"]:
        raise ValueError("Archive filename does not match the public registry")
    members = read_member_map(info["archive"], kind, info["members"])
    restore(args.archive, root, kind, info["sha256"], members, args.verify_only)

if __name__ == "__main__":
    main()
