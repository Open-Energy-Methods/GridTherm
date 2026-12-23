"""Install GT-229 saved checkpoints without overwriting newer valid progress.

Run before the frozen GT-228 annual runner. Fingerprints are checked against
the exact scenario and executable sources. Does not launch simulations.
"""
import gzip
import json
from pathlib import Path
import shutil
import sys
import argparse
import numpy as np
from audit import fingerprint,case_inputs,experiment_inputs,SEED,OUT


def validated(path,job,inputs,sensor):
    with gzip.open(path,"rt") as fp:
        data=json.load(fp)
    d,g,t,a,c,warm=inputs
    if data["fingerprint"] != fingerprint(job,d,g,a,c,sensor):
        raise RuntimeError(f"checkpoint fingerprint mismatch: {path}")
    rows=data["rows"]
    if not rows or len(rows)>len(a) or not all(r["h"]==i and r["mode"]==job[-1]
                                              for i,r in enumerate(rows)):
        raise RuntimeError(f"invalid chronological prefix: {path}")
    return data


def restore(seed=SEED):
    cache=Path("cache228")
    cache.mkdir(exist_ok=True)
    inputs=case_inputs("annual","full",seed)
    sensor=experiment_inputs(seed,"stress" if seed%2==0 else "sampled",len(inputs[3]),inputs[-1])
    for mode in ("adaptive","refined"):
        job=("annual","full",seed,mode)
        name=f"annual_full_{seed}_{mode}.csv.checkpoint.json.gz"
        saved=OUT/"checkpoints"/name
        target=cache/name
        data=validated(saved,job,inputs,sensor)
        if target.exists():
            old=validated(target,job,inputs,sensor)
            same=min(len(old["rows"]),len(data["rows"]))
            for x,y in zip(old["rows"][:same],data["rows"][:same]):
                if {k:v for k,v in x.items() if k!="seconds"}!={k:v for k,v in y.items() if k!="seconds"}:
                    raise RuntimeError("divergent existing checkpoint; preserve both for review")
            if len(old["rows"])>=len(data["rows"]):
                print("retained",target,len(old["rows"]))
                continue
        tmp=target.with_suffix(".restore.tmp")
        shutil.copyfile(saved,tmp)
        tmp.replace(target)
        print("restored",target,len(data["rows"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=SEED)
    restore(p.parse_args().seed)
