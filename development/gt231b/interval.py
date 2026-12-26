"""Newly added matched hours separated from already audited GT231A prefix."""
from pathlib import Path
import zipfile,io
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
A=OUT.parent/"gt231"
MODES=("ranked","refined","adaptive")

def compare(previous,current):
    if not np.array_equal(previous.h,np.arange(len(previous))) or not np.array_equal(current.h,np.arange(len(current))):
        raise ValueError("non-contiguous score indices")
    if len(previous)>=len(current):raise ValueError("no new matched interval")
    np.testing.assert_allclose(previous[list(MODES)],current.iloc[:len(previous)][list(MODES)],rtol=0,atol=1e-8)
    rows=[]
    for mode in MODES:
        f=current[mode].iloc[len(previous):]
        total=float(current[mode].sum())
        prior=float(previous[mode].sum())
        new=float(f.sum())
        np.testing.assert_allclose(total,prior+new,rtol=0,atol=1e-7)
        rows.append(dict(mode=mode,previous_scored_hours=len(previous),new_scored_hours=len(f),
                         new_ENS_MWh=new,previous_ENS_MWh=prior,cumulative_ENS_MWh=total,
                         new_shortage_hours=int((f>1e-6).sum()),new_peak_hourly_ENS=float(f.max())))
    return rows

def analyze(archive):
    result=[]
    with zipfile.ZipFile(archive) as z:
        for seed in (45901,45902,45903):
            prev=pd.read_csv(io.BytesIO(z.read(f"development/gt231/{seed}/paired_hourly.csv.gz")),compression="gzip")
            curr=pd.read_csv(A/str(seed)/"paired_hourly.csv.gz")
            for r in compare(prev,curr):result.append(dict(seed=seed,**r))
    f=pd.DataFrame(result);f.to_csv(OUT/"incremental_interval.csv",index=False);print(f.to_string(index=False))
