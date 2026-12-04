"""Check the pinned upstream checkout and its input correspondence."""
import argparse
import subprocess
from pathlib import Path
from _integrity import REPO, load, require_hash, target

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('upstream', type=Path, help='Path to existing AP-Twin Git checkout')
    args = ap.parse_args()
    m = load(REPO / 'interface/source_input_index.json')
    commit = subprocess.check_output(['git', '-C', str(args.upstream), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != m['commit']:
        raise ValueError(f'Unexpected upstream commit: {commit}')
    for r in m['public_files']:
        require_hash(target(args.upstream, r['path']), r['sha256'])
        print('VERIFIED:', r['path'])
    print(f'PASS: pinned commit and {len(m["public_files"])} upstream files.')
    print('Historical input snapshot remains separate; no files were changed.')

if __name__ == '__main__':
    main()
