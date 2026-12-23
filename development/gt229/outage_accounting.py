"""Energy accounting during contiguous transformer-outage episodes.

Observed policy differences are not a causal isolation of storage versus AC
dispatch. The SOC at an event start includes its entire causal prehistory.
"""
import argparse
import numpy as np
import pandas as pd
from audit import case_inputs,SEED,OUT,experiment_inputs,read_mode,MODES
from gridtherm.network_dispatch import ETA

def account(seed=SEED,source="saved"):
    inputs=case_inputs("annual","full",seed)
    d,g,t,a,c,warm=inputs
    sensor=experiment_inputs(seed,"stress" if seed%2==0 else "sampled",len(a),warm)
    frames={m:read_mode(m,seed,inputs,sensor,source) for m in MODES}
    n=min(map(len,frames.values()))
    av=np.array([top.transformers for top in t[:n]])
    off=(~av).any(1)
    starts=np.flatnonzero(off & ~np.r_[False,off[:-1]])
    ends=np.flatnonzero(off & ~np.r_[off[1:],False])+1
    rows=[]
    for i,(start,end) in enumerate(zip(starts,ends)):
        if end<=warm:continue
        lo=max(start,warm)
        for mode,f in frames.items():
            f=f.iloc[:n]
            x=f.iloc[lo:end]
            soc0=float(f.soc.iloc[lo-1]) if lo else 0.
            soc1=float(x.soc.iloc[-1])
            ch=float(x.charge.sum());dis=float(x.discharge.sum())
            np.testing.assert_allclose(soc1-soc0,ETA*ch-dis/ETA,rtol=0,atol=1e-6)
            rows.append(dict(seed=seed,event=i,mode=mode,score_start=lo-warm,
                score_end_exclusive=end-warm,hours=end-lo,
                left_censored=start<warm,right_censored=end==n and n<len(a),
                transformer_hours=int((~av[lo:end]).sum()),start_soc=soc0,end_soc=soc1,
                charge=ch,discharge=dis,ENS=x.ens.sum(),shortage_hours=int((x.ens>1e-6).sum())))
    out=pd.DataFrame(rows)
    out.to_csv(OUT/"transformer_outage_accounting.csv",index=False)
    print(out.to_string(index=False))
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",choices=["saved","cache"],default="saved")
    p.add_argument("--seed",type=int,default=SEED)
    a=p.parse_args()
    account(a.seed,a.source)
