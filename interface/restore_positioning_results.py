#!/usr/bin/env python3
"""Verify CP archives or restore them into a NEW, separate workspace (Python 3.9+)."""
import argparse
import csv
import hashlib
import os
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

REGISTRY = Path(__file__).resolve().parents[1] / 'provenance' / 'positioning_supplements'


def digest(stream, out=None):
    h = hashlib.sha256()
    count = 0
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        h.update(block)
        count += len(block)
        if out is not None:
            out.write(block)
    return h.hexdigest(), count


def native(p):
    if os.name == 'nt':
        s = str(p.absolute())
        if s.startswith('\\\\?\\'):
            return Path(s)
        return Path('\\\\?\\UNC\\' + s[2:] if s.startswith('\\\\') else '\\\\?\\' + s)
    return p


def read_registry(registry):
    with (registry / 'cp_package_index.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    archives = {r['checkpoint']: r for r in rows}
    if len(archives) != len(rows):
        raise ValueError('Duplicate checkpoint')
    groups = {r['archive']: {} for r in rows}
    by_archive = {r['archive']: r['checkpoint'] for r in rows}
    if len(by_archive) != len(rows):
        raise ValueError('Duplicate archive name')
    seen = set()
    with (registry / 'cp_file_index.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            name = r['path']
            p = PurePosixPath(name)
            if (p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name or
                len(p.parts) < 4 or p.parts[:2] != ('ap_sensitivity_analysis', 'outputs') or
                p.as_posix() != name or name.casefold() in seen or
                by_archive.get(r['archive']) != p.parts[2]):
                raise ValueError(f'Unsafe or duplicate path: {name}')
            seen.add(name.casefold())
            groups[r['archive']][name] = (r['sha256'], int(r['bytes']))
    for cp, r in archives.items():
        archive = PurePosixPath(r['archive'])
        if (len(archive.parts) != 1 or archive.suffix != '.zip' or
                any(c in str(archive) or c in cp for c in ('/', chr(92), ':'))):
            raise ValueError('Invalid archive name')
        if not cp.startswith('cp'):
            raise ValueError('Invalid checkpoint identity')
        members = groups[r['archive']]
        if len(members) != int(r['files']) or sum(v[1] for v in members.values()) != int(r['original_bytes']):
            raise ValueError(f'Inconsistent manifest: {cp}')
    return archives, groups


def verify_one(archive, record, members, target=None):
    with archive.open('rb') as f:
        if digest(f) != (record['sha256'], int(record['archive_bytes'])):
            raise ValueError(f'Archive SHA-256 or size mismatch: {archive.name}')
    with zipfile.ZipFile(archive) as z:
        infos = z.infolist()
        if len(infos) != len(members) or {i.filename for i in infos} != set(members):
            raise ValueError(f'Archive membership mismatch: {archive.name}')
        for info in infos:
            expected = members[info.filename]
            if (info.is_dir() or stat.S_ISLNK(info.external_attr >> 16) or info.file_size != expected[1]):
                raise ValueError(f'Unexpected member type/size: {info.filename}')
            with z.open(info) as src:
                if target is None:
                    observed = digest(src)
                else:
                    dest = native(target.joinpath(*PurePosixPath(info.filename).parts))
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.open('xb') as out:
                        observed = digest(src, out)
                    with dest.open('rb') as written:
                        if digest(written) != expected:
                            raise ValueError(f'Restored file mismatch: {info.filename}')
                if observed != expected:
                    raise ValueError(f'Member mismatch: {info.filename}')
    print(f'PASS: {archive.name}, {len(members)} members', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archives', required=True, type=Path)
    choose = p.add_mutually_exclusive_group(required=True)
    choose.add_argument('--checkpoint', action='append')
    choose.add_argument('--all', action='store_true')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--verify-only', action='store_true')
    mode.add_argument('--destination', type=Path)
    p.add_argument('--allow-saved-results', '--allow-historical-artifacts', dest='allow_saved_results', action='store_true', help='Acknowledge that saved results can contain held-out evidence')
    args = p.parse_args()
    # These are experiment outputs, not development-only training inputs.
    if not args.allow_saved_results:
        p.error('Explicit --allow-saved-results is required for every checkpoint.')
    records, groups = read_registry(REGISTRY)
    cps = sorted(records) if args.all else args.checkpoint
    if len(set(cps)) != len(cps) or any(cp not in records for cp in cps):
        p.error('Unknown/duplicate checkpoint; available: ' + ', '.join(sorted(records)))
    archives = args.archives.resolve(strict=True)
    target = None
    if args.destination is not None:
        target = args.destination.absolute()
        if target.exists() or target.is_symlink():
            p.error('Destination already exists; choose a NEW directory.')
        parent = target.parent.resolve(strict=True)
        target = parent / target.name
        if shutil.disk_usage(parent).free < sum(int(records[c]['original_bytes']) for c in cps):
            p.error('Insufficient free space.')
    stage = None
    try:
        if target is not None:
            stage = Path(tempfile.mkdtemp(prefix='.cp_restore_', dir=target.parent))
        for cp in cps:
            r = records[cp]
            verify_one(archives / r['archive'], r, groups[r['archive']], stage)
        if stage is not None:
            if target.exists() or target.is_symlink():
                raise FileExistsError(target)
            try:
                stage.rename(target)
                stage = None
            except PermissionError:
                if os.name != 'nt' or target.exists() or target.is_symlink():
                    raise
                # Some Windows locations prohibit renaming a populated directory.
                # All archive members were already verified. Create a NEW
                # destination and verify every copied member again.
                shutil.copytree(native(stage), native(target), dirs_exist_ok=False)
                for cp in cps:
                    for name, expected in groups[records[cp]['archive']].items():
                        path = native(target.joinpath(*PurePosixPath(name).parts))
                        with path.open('rb') as f:
                            if digest(f) != expected:
                                raise ValueError(f'Restored file mismatch: {name}')
            print(f'RESTORED: {target}')
        print(f'PASS: {len(cps)} archives, {sum(int(records[c]["files"]) for c in cps)} files.')
        print('Saved results only; no independent test or redistribution permission is implied.')
    finally:
        if stage is not None:
            shutil.rmtree(native(stage))


if __name__ == '__main__':
    main()
