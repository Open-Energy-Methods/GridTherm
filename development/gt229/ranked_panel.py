"""Predeclared independent annual ranked reference panel for later pairing.

No MPC results or confidence claims are inferred from this baseline alone.
"""
from pathlib import Path
import sys
import argparse
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"gt228"))
from run import study
from report import verify

SEEDS=(45900,45901,45902,45903)


def one(seed, audit_only=False):
    job=("annual","full",seed,"ranked")
    path=(OUT.parent/"gt228"/"annual_ranked_45900.csv.gz" if seed==45900 else OUT/f"annual_full_{seed}_ranked.csv.gz")
    if audit_only:
        f=pd.read_csv(path,dtype={"event":str})
    else:
        f=pd.read_csv(study(job),dtype={"event":str})
    r=verify(f,*job)
    if not audit_only and seed!=45900:
        f.to_csv(path,index=False,compression=dict(method="gzip",mtime=0))
    print("verified ranked",seed,len(f),r["ens"],flush=True)
    return r


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--audit-only",action="store_true")
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    Path("cache228").mkdir(exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        rows=list(pool.map(one,SEEDS,[a.audit_only]*len(SEEDS)))
    pd.DataFrame(rows).to_csv(OUT/"ranked_panel.csv",index=False)
