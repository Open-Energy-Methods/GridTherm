"""Recovered selection and validation helpers; original A payloads are unavailable."""
from pathlib import Path
import sys,json,hashlib
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'gt229'))
from resume import validated
from audit import case_inputs,experiment_inputs

def digest(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def select(existing,saved):
    if existing is None:return saved
    if existing['fingerprint']!=saved['fingerprint']:raise ValueError('fingerprint mismatch')
    n=min(len(existing['rows']),len(saved['rows']))
    if digest(existing['rows'][:n])!=digest(saved['rows'][:n]):raise ValueError('divergent historical records; no overwrite')
    return existing if len(existing['rows'])>=len(saved['rows']) else saved
