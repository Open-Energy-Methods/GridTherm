#!/usr/bin/env python3
"""Verify byte-exact snapshots; no Git operations."""
from pathlib import Path
import hashlib, argparse, re

ROOT=Path(__file__).resolve().parents[1]
MANIFEST='research/freeze_manifest_v070e.sha256'

def sha(path):
    with Path(path).open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def verify(root, manifest=MANIFEST, relocations=None):
    root=Path(root).resolve(); relocations=relocations or {}; seen=set()
    for row in (root/manifest).read_text(encoding='utf-8').splitlines():
        digest,name=row.split('  ',1)
        if not re.fullmatch('[a-f0-9]{64}',digest) or name in seen: raise ValueError(f'Invalid manifest row: {row}')
        seen.add(name); p=(root/relocations.get(name,name)).resolve()
        if root not in p.parents or not p.is_file() or sha(p)!=digest: raise ValueError(f'Frozen file mismatch: {name}')
    if not seen: raise ValueError('Empty manifest')
    return len(seen)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=ROOT);a=ap.parse_args()
    n=verify(a.root);d=verify(a.root,'research/freeze_manifest_v070d.sha256',{'README.md':'research/frozen_v070d/README.md','pyproject.toml':'research/frozen_v070d/pyproject.toml'})
    print(f'PASS: {n} current and {d} previous frozen file hashes.')
if __name__=='__main__': main()
