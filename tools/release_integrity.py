#!/usr/bin/env python3
"""Verify byte-exact snapshots; no Git operations."""
from pathlib import Path
import hashlib, argparse, re

ROOT=Path(__file__).resolve().parents[1]
MANIFEST='research/freeze_manifest_v070e.sha256'
FINAL_E_RELOCATIONS={'README.md': 'research/frozen_v070e/README.md', 'pyproject.toml': 'research/frozen_v070e/pyproject.toml', 'tools/release_integrity.py': 'research/frozen_v070e/tools/release_integrity.py', '.github/workflows/research-ci.yml': 'research/frozen_v070e/research-ci.yml'}
CANDIDATE_RELOCATIONS={'README.md': 'research/frozen_v070e/README.md', 'pyproject.toml': 'research/frozen_v070e/pyproject.toml', 'tools/release_integrity.py': 'research/frozen_v070e/tools/release_integrity.py', '.github/workflows/research-ci.yml': 'research/frozen_v070e/research-ci.yml', 'PUBLICATION.md': 'research/publication_v070/PUBLICATION_candidate.md'}
PUBLICATION_MANIFEST='research/publication_v070/publication_manifest.sha256'
CANDIDATE_MANIFEST='research/publication_v070/candidate_manifest.sha256'
RC_MANIFEST='research/qualification_v090/manifest.sha256'
PUBLICATION_RELOCATIONS={p: 'research/frozen_v070_final/'+p for p in ['README.md', 'pyproject.toml', 'CITATION.cff', 'tools/release_integrity.py']}

def sha(path):
    with Path(path).open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def verify(root, manifest=MANIFEST, relocations=None):
    root=Path(root).resolve(); seen=set()
    # Manifest keys are repository-relative POSIX paths, including on Windows.
    manifest=str(manifest).replace(chr(92), "/")
    if relocations is None and manifest==MANIFEST and (root/'research/frozen_v070e/README.md').is_file():
        relocations=FINAL_E_RELOCATIONS
    if relocations is None and manifest==PUBLICATION_MANIFEST and (root/RC_MANIFEST).is_file():
        relocations=PUBLICATION_RELOCATIONS
    relocations=relocations or {}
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
    print(f'PASS: {n} historical Phase E and {d} Phase D frozen file hashes.')
    if (a.root/CANDIDATE_MANIFEST).is_file():
        c=verify(a.root,CANDIDATE_MANIFEST,CANDIDATE_RELOCATIONS)
        f=verify(a.root,PUBLICATION_MANIFEST)
        print(f'PASS: {c} historical publication-candidate and {f} final publication manifest entries.')
    if (a.root/RC_MANIFEST).is_file():
        print(f'PASS: {verify(a.root,RC_MANIFEST)} release-candidate file hashes.')
if __name__=='__main__': main()
