"""Verify experiment source and inputs, including the notebook's cell-source identity."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'interface'))
from _integrity import REPO, exact_registry, load, require_hash, target

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True, help='Exact source workspace')
    ap.add_argument('--private-registry', type=Path, required=True, help='Preserved original registry for the byte-exact source check')
    args = ap.parse_args()
    m = exact_registry(REPO / 'provenance/e003_replay_requirements.json', args.private_registry, 'original_files')
    failures = []
    for name, digest in m['original_files'].items():
        try:
            require_hash(target(args.root, name), digest)
        except (OSError, ValueError) as e:
            failures.append(str(e))
    for name in ['E003_RL_ROIHU_SELF_CONTAINED.ipynb', 'E003_RL_ROIHU_SELF_CONTAINED_EXECUTED.ipynb']:
        try:
            nb = load(args.root / name)
            payload = [[str(c.get('cell_type', '')), ''.join(c.get('source', []))] for c in nb['cells']]
            digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')).hexdigest()
            if digest != m['campaign_notebook_cell_source_sha256']:
                failures.append(f'Notebook source identity mismatch: {name}')
        except (OSError, ValueError, KeyError) as e:
            failures.append(str(e))
    if failures:
        print('\n'.join(failures))
        raise SystemExit(f'FAIL: {len(failures)} verification errors')
    print(f'PASS: {len(m["original_files"])} original file checksums and both notebook source identities.')
    print('Byte integrity only; this does not establish numerical reproducibility or redistribution permission.')

if __name__ == '__main__':
    main()
