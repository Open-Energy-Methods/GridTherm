"""Matched empirical thermal exceedance-hours and hot-spot peak context."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"gt229"))
from audit import case_inputs,SEED,experiment_inputs,read_mode,MODES

def analyze(seed=SEED,source="saved"):
    inp=case_inputs("annual","full",seed)
    d,g,t,a,c,warm=inp
    sensor=experiment_inputs(seed,"stress" if seed%2==0 else "sampled",len(a),warm)
    frames={m:read_mode(m,seed,inp,sensor,source) for m in MODES}
    n=min(map(len,frames.values()))
    rows=[]; peaks=[]
    for mode,f in frames.items():
        f=f.iloc[warm:n]
        for field,thresholds in (("hot",[90,95,100,105,108,109,110]),
                                 ("oil",[80,85,90,93,94,95]),
                                 ("ctrl_hot",[90,95,100,105,108,109])):
            for thresh in thresholds:
                vals=f[field].to_numpy()
                rows.append(dict(mode=mode,field=field,threshold_C=thresh,hours=len(vals),
                    hours_above=int((vals>thresh+1e-7).sum()),
                    peak_C=float(vals.max()),p99_C=float(np.quantile(vals,.99))))
        for field in ("hot","oil","ctrl_hot"):
            ix=f[field].idxmax()
            r=f.loc[ix]
            h=int(r.h)
            peaks.append(dict(mode=mode,field=field,absolute_hour=h,scored_hour=h-warm,
                value_C=r[field],ambient_C=a[h],ENS=r.ens,charge=r.charge,discharge=r.discharge,
                SOC=r.soc,transformer_outage=not all(t[h].transformers),line_outage=bool(t[h].failed_lines)))
    pd.DataFrame(rows).to_csv(OUT/"thermal_exceedance_hours.csv",index=False)
    pp=pd.DataFrame(peaks)
    pp.to_csv(OUT/"thermal_peak_context.csv",index=False)
    print(pp.to_string(index=False))
    return pp

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",choices=["saved","cache"],default="saved")
    p.add_argument("--seed",type=int,default=SEED)
    a=p.parse_args()
    analyze(a.seed,a.source)
