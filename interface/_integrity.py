"""Shared, standard-library integrity checks for AP-Twin release tools."""
import hashlib
import json
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[1]

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def target(root, name):
    p = PurePosixPath(name)
    if not p.parts or p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:
        raise ValueError(f'Unsafe relative path: {name}')
    root = Path(root).resolve()
    out = root
    for part in p.parts:
        out = out / part
        if out.is_symlink():
            raise ValueError(f'Symbolic link refused: {out}')
    return out

def require_hash(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f'Checksum mismatch: {path}')
    return actual

def workspace(path, *, allow_public=False):
    p = Path(path).resolve()
    if p == REPO or REPO in p.parents:
        raise ValueError('Use a working copy outside the release repository.')
    if not (p / '.aptwin_reproduction_workspace').is_file():
        raise ValueError('Create the workspace marker only in a separate disposable working copy.')
    legacy = (p / 'E003_RL_ROIHU_SELF_CONTAINED.ipynb').is_file()
    public = allow_public and (p / 'e003_layout_optimization.ipynb').is_file()
    if not (legacy or public):
        raise ValueError('Expected a separate E003 implementation workspace.')
    return p

def exact_registry(public_path, private_path, inventory_field):
    public = load(public_path)
    require_hash(private_path, public['private_registry_sha256'])
    original = load(private_path)
    actual = original[inventory_field]
    named = public[inventory_field]
    if any(actual.get(name) != h for name, h in named.items()):
        raise ValueError('Exact-source registry differs from its public counterpart.')
    unavailable = sorted(h for name, h in actual.items() if name not in named)
    if unavailable != sorted(public['private_entry_sha256']):
        raise ValueError('Exact-source registry does not match preserved private entries.')
    return original
