"""Verify or extract the published training/validation inputs into a new directory."""
import argparse
from pathlib import Path
from _integrity import REPO, target
from _public_inputs import read_training_inputs

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--verify-only", action="store_true")
    output.add_argument("--destination", type=Path)
    args = parser.parse_args()
    inputs = read_training_inputs(args.archive)
    if args.destination is not None:
        path = args.destination.resolve()
        if path.exists() or path == REPO or REPO in path.parents:
            parser.error("Choose a new directory outside the release repository.")
        path.mkdir()
        for rel,payload in inputs.items():
            dest=target(path, rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as f:
                f.write(payload)
    print(f"PASS: {len(inputs)} verified training/validation inputs; no held-out data.")
if __name__ == "__main__":
    main()
