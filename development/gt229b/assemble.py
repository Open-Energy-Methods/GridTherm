"""Reconstruct the exact GT-229 continuation from the 4368-hour base + suffix.
Run from GridTherm root after applying GT-228, GT-229 checkpoint v1, and this delta.
Does not launch a simulation or modify frozen controller source.
"""
import gzip
import lzma
import json
import hashlib
from pathlib import Path
import sys
import argparse

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"gt229"))
from resume import validated
from audit import case_inputs,experiment_inputs,SEED

def digest(rows):
    # Canonical numerical record content, including original elapsed timings.
    raw=json.dumps(rows,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()

def read(path):
    opener=lzma.open if path.suffix==".xz" else gzip.open
    with opener(path,"rt") as fp:
        return json.load(fp)

def combine(base,patch):
    n=patch["base_hours"]
    if base["fingerprint"]!=patch["fingerprint"]:
        raise ValueError("checkpoint fingerprint mismatch")
    if len(base["rows"])<n or digest(base["rows"][:n])!=patch["base_rows_sha256"]:
        raise ValueError("base checkpoint prefix differs")
    tail=patch["rows"]
    if not tail or any(r["h"]!=n+i or r["mode"]!=patch["mode"] for i,r in enumerate(tail)):
        raise ValueError("invalid suffix")
    combined=base["rows"][:n]+tail
    if len(combined)!=patch["end_hours"] or digest(combined)!=patch["combined_rows_sha256"]:
        raise ValueError("combined digest mismatch")
    prefix=min(len(base["rows"]),len(combined))
    if digest(base["rows"][:prefix])!=digest(combined[:prefix]):
        raise ValueError("existing later checkpoint differs; retain for review")
    return {"fingerprint":base["fingerprint"],"rows":combined if len(combined)>len(base["rows"]) else base["rows"]}

def restore(seed=SEED):
    inp=case_inputs("annual","full",seed)
    sensor=experiment_inputs(seed,"stress" if seed%2==0 else "sampled",len(inp[3]),inp[-1])
    targets=[]
    for mode in ("adaptive","refined"):
        name=f"annual_full_{seed}_{mode}.csv.checkpoint.json.gz"
        target=OUT.parent/"gt229"/"checkpoints"/name
        job=("annual","full",seed,mode)
        base=validated(target,job,inp,sensor)
        patch=read(OUT/(mode+"_suffix.json.xz"))
        if patch["mode"]!=mode:raise ValueError("suffix mode mismatch")
        data=combine(base,patch)
        # Validate both reconstructions before writing either.
        targets.append((target,data))
    for target,data in targets:
        tmp=target.with_suffix(".assemble.tmp")
        with gzip.open(tmp,"wt") as fp:
            json.dump(data,fp,allow_nan=False,separators=(",",":"))
        tmp.replace(target)
        print("assembled",target,len(data["rows"]))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=SEED)
    restore(p.parse_args().seed)
