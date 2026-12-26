"""Descriptive telemetry-age and headroom diagnostic on the audited common prefix."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"gt229"))
from audit import case_inputs,SEED,experiment_inputs,read_mode

def analyze(seed=SEED,source="saved"):
    inp=case_inputs("annual","full",seed)
    d,g,t,a,c,warm=inp
    sensor=experiment_inputs(seed,"stress" if seed%2==0 else "sampled",len(a),warm)
    frames={m:read_mode(m,seed,inp,sensor,source) for m in ("adaptive","refined")}
    n=min(map(len,frames.values()))
    lat=sensor[-1][:n]
    stamp=np.where(lat>=0,np.arange(n)[:,None]-lat,-1)
    last=np.maximum.accumulate(stamp,axis=0)
    # No observation yet is represented by age NaN, not a fictional old sample.
    age=np.where(last>=0,np.arange(n)[:,None]-last,np.nan)
    accepted=(stamp>np.vstack([np.full((1,2),-1),last[:-1]]))
    full_blackout=np.all(lat<0,axis=1)
    start=warm+24*200
    phases=np.select([(np.arange(n)>=start-48)&(np.arange(n)<start),
                      (np.arange(n)>=start)&(np.arange(n)<start+48),
                      (np.arange(n)>=start+48)&(np.arange(n)<start+96)],
                     ["pre_blackout_48h","scheduled_blackout_48h","post_blackout_48h"],default="other")
    out=[]; hourly=[]
    for mode,f in frames.items():
        f=f.iloc[:n]
        # Independent audit previously confirms bound state and bound peak.
        true_state=np.stack([f[[f"true_oil{j}",f"true_grad{j}"]].to_numpy() for j in range(2)],axis=1)
        upper_state=np.stack([f[[f"upper_oil{j}",f"upper_grad{j}"]].to_numpy() for j in range(2)],axis=1)
        gap=(upper_state-true_state).sum(axis=2)
        assert np.min(upper_state-true_state)>-1e-6
        e=pd.DataFrame(dict(mode=mode,h=np.arange(n),phase=phases,score=np.arange(n)>=warm,
             delivery_age_max=np.where(np.isfinite(age).any(1),np.max(np.where(np.isfinite(age),age,-1),axis=1),np.nan),delivered=accepted.sum(1),
             no_delivery=full_blackout,ambient=a[:n],ENS=f.ens,
             true_hot=f.hot,upper_hot=f.ctrl_hot,upper_hot_slack=109-f.ctrl_hot,
             upper_oil_slack=94-f.ctrl_oil,state_gap_max=gap.max(axis=1)))
        hourly.append(e)
        for phase,x in e[e.score].groupby("phase"):
            out.append(dict(mode=mode,phase=phase,hours=len(x),max_age_h=x.delivery_age_max.max(),
              no_delivery_hours=int(x.no_delivery.sum()),accepted_updates=int(x.delivered.sum()),
              ENS=x.ENS.sum(),true_hot_max=x.true_hot.max(),upper_hot_max=x.upper_hot.max(),
              min_upper_hot_slack=x.upper_hot_slack.min(),min_upper_oil_slack=x.upper_oil_slack.min(),
              max_state_gap_K=x.state_gap_max.max()))
    summary=pd.DataFrame(out)
    summary.to_csv(OUT/"telemetry_summary.csv",index=False)
    pd.concat(hourly).to_csv(OUT/"telemetry_hourly.csv.gz",index=False,
                              compression=dict(method="gzip",mtime=0))
    print(summary.to_string(index=False))
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",choices=["saved","cache"],default="saved")
    p.add_argument("--seed",type=int,default=SEED)
    a=p.parse_args()
    analyze(a.seed,a.source)
