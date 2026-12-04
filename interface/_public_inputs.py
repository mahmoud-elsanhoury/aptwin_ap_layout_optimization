"""Read the public training/validation supplement without touching held-out data."""
import csv
import hashlib
from pathlib import Path, PurePosixPath
import zipfile

from _integrity import REPO, require_hash

PUBLIC_INPUTS = "aptwin_training_validation_inputs.zip"
PREFIX = "inputs/upstream_snapshot/"

def read_training_inputs(archive):
    archive = Path(archive)
    if archive.name != PUBLIC_INPUTS:
        raise ValueError(f"Expected {PUBLIC_INPUTS}")
    with (REPO / "provenance/package_index.csv").open(newline="", encoding="utf-8-sig") as f:
        registry = {r["archive"]:r for r in csv.DictReader(f)}
    require_hash(archive, registry[PUBLIC_INPUTS]["sha256"])
    with (REPO / "provenance/input_file_index.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["archive"] == PUBLIC_INPUTS]
    expected = {r["path"]:r for r in rows}
    if len(expected) != len(rows) or len(expected) != int(registry[PUBLIC_INPUTS]["files"]):
        raise ValueError("Invalid training/validation member inventory")
    out = {}
    with zipfile.ZipFile(archive) as z:
        if len(z.infolist()) != len(expected) or set(z.namelist()) != set(expected):
            raise ValueError("Unexpected public input archive members")
        for info in z.infolist():
            name = info.filename
            rel = name.removeprefix(PREFIX)
            p = PurePosixPath(rel)
            if (not name.startswith(PREFIX) or not p.parts or p.is_absolute() or
                ".." in p.parts or "\\" in rel or ":" in rel or p.as_posix() != rel
                or "test" in p.name.lower() or "predictions" in p.parts
                or info.is_dir()):
                raise ValueError(f"Non-development input refused: {name}")
            data = z.read(info)
            row = expected[name]
            if len(data) != int(row["bytes"]) or hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Public input checksum mismatch: {name}")
            out[rel] = data
    return out
