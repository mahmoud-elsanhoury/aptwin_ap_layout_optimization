#!/usr/bin/env python3
"""Prepare an isolated CP workspace from verified public training and validation inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from _integrity import REPO, load, require_hash, sha256, target
from _public_inputs import read_training_inputs

SOURCE_DIRS = {'availability', 'config', 'experiments', 'planning', 'positioning', 'tests', 'reference_assets'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination', type=Path)
    p.add_argument('--inputs', type=Path, required=True, help='Published training/validation supplement ZIP')
    args = p.parse_args()
    dest = args.destination.resolve()
    if dest.exists() or dest == REPO or REPO in dest.parents:
        p.error('Choose a new directory outside the release repository.')
    cp = REPO / 'ap_sensitivity_analysis'
    staged = read_training_inputs(args.inputs)
    cp1 = load(cp / 'provenance/cp1/run_manifest.json')
    for r in cp1['inputs']:
        rel = r['path'].replace('\\', '/')
        if hashlib.sha256(staged[rel]).hexdigest() != r['sha256']:
            raise ValueError(f'CP1 verified input mismatch: {rel}')
    with (cp / 'file_index.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            rel = r['release_path']
            if rel.split('/')[0] not in SOURCE_DIRS:
                continue
            src = target(cp, rel)
            require_hash(src, r['sha256'])
            name = 'ap_sensitivity_analysis/' + rel
            data = src.read_bytes()
            if name in staged and staged[name] != data:
                raise ValueError(f'Frozen snapshot / CP source conflict: {name}')
            staged[name] = data
    frozen = 'outputs/cp1/frozen_positioning_config.json'
    if json.loads(staged['ap_sensitivity_analysis/'+frozen]) != load(cp/'canonical'/frozen):
        raise ValueError('CP1 frozen configuration mismatch')
    dest.mkdir(parents=True, exist_ok=False)
    for rel, data in staged.items():
        out = target(dest, rel)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open('xb') as f:
            f.write(data)
        require_hash(out, hashlib.sha256(data).hexdigest())
    report = {'public_input_archive_sha256': sha256(args.inputs), 'cp1_input_hashes_verified':len(cp1['inputs']), 'files':{rel:hashlib.sha256(data).hexdigest() for rel,data in sorted(staged.items())}, 'scope':'Published training/validation assembly; not fresh preprocessing. No official-test inputs or predictions restored. CP2-CP5 exact historical replay requires additional artifacts.'}
    (dest/'CP_WORKSPACE_MANIFEST.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(f'PASS: {len(staged)} files staged; {len(cp1["inputs"])} CP1 input hashes matched.')
    print('No training, optimization, or official-test inputs restored.')
    print('Workspace:', dest)

if __name__ == '__main__':
    main()
