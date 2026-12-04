#!/usr/bin/env python3
"""Run the original E003 notebook through Section 12 in a new training workspace."""
import argparse
import hashlib
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernel', required=True, help='Jupyter kernel for the original GH200 environment')
    parser.add_argument('--execute', action='store_true', help='Explicitly authorize training and prerequisite optimization')
    args = parser.parse_args()
    if not args.execute:
        parser.error('Training and one-swap evaluation require --execute')
    root = Path(__file__).resolve().parent
    if Path.cwd().resolve() != root:
        parser.error('Run from the fresh campaign directory')
    record = json.loads((root/'PORTABLE_CAMPAIGN_MANIFEST.json').read_text())
    if record.get('historical_results_copied') is not False:
        raise RuntimeError('Not a fresh campaign')
    for forbidden in ('e003_outputs', 'e003_work', 'e003_evaluation', 'e003_final_test', 'NOT_IN_DEVELOPMENT_RUNPACK'):
        if (root/forbidden).exists():
            raise RuntimeError(f'Fresh preparation refuses existing {forbidden}; use a new workspace')
    if list(root.rglob('*_test.csv')):
        raise RuntimeError('Official-test CSV found')
    for name, row in record['files'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != row['prepared_sha256']:
            raise RuntimeError(f'Prepared input identity mismatch: {name}')
    import nbformat
    from nbclient import NotebookClient
    path = root/'E003_RL_ROIHU_SELF_CONTAINED.ipynb'
    nb = nbformat.read(path, as_version=4)
    stop = [i for i,c in enumerate(nb.cells) if re.search(r'(?mi)^\s*#+\s*Section\s+13\b', c.source)]
    if len(stop) != 1:
        raise RuntimeError(f'Cannot identify unique Section 13 boundary: {stop}')
    nb.cells = nb.cells[:stop[0]]
    out = root/'E003_FRESH_PREREQUISITES_EXECUTED.ipynb'
    print('Executing original cells through Section 12; later legacy search stages are not executed.', flush=True)
    try:
        NotebookClient(nb, timeout=None, kernel_name=args.kernel, resources={'metadata': {'path': str(root)}}, allow_errors=False).execute()
    finally:
        nbformat.write(nb, out)
    if hashlib.sha256(path.read_bytes()).hexdigest() != record['files'][path.name]['prepared_sha256']:
        raise RuntimeError('Source notebook changed')
    print('Prerequisite notebook completed; original source unchanged.')
    print('Review stage markers and completion status before starting fixed-work search.')

if __name__ == '__main__':
    main()
