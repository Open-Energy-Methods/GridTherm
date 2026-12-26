"""Descriptive matched risk-stratum comparisons; no causal/statistical claim."""
from pathlib import Path
import numpy as np
import pandas as pd
import argparse,sys
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"gt229"))
from audit import case_inputs,SEED,experiment_inputs,read_mode,MODES

def make_masks(ambient,demand,av,line,ranked_hot,a90,d90):
    ambient,demand,av,line,ranked_hot=map(np.asarray,(ambient,demand,av,line,ranked_hot))
    n=len(ambient)
    assert demand.shape==line.shape==ranked_hot.shape==(n,) and av.shape==(n,2)
    av=av.astype(bool);line=line.astype(bool)
    normal=av.all(1)&~line
    transformer=(~av).any(1)
    line_only=av.all(1)&line
    assert np.all(normal.astype(int)+transformer.astype(int)+line_only.astype(int)==1)
    return {
        "all_scored":np.ones(n,dtype=bool),
        "ambient_top_decile_full_input":ambient>=a90,
        "demand_top_decile_full_input":demand>=d90,
        "normal_topology":normal,
        "transformer_outage":transformer,
        "line_outage_no_transformer_outage":line_only,
        "ranked_hot_above_108C":ranked_hot>108,
    }

def analyze(seed=SEED,source="saved"):
    inp=case_inputs("annual","full",seed)
    d,g,t,a,c,warm=inp
    sensor=experiment_inputs(seed,"stress" if seed%2==0 else "sampled",len(a),warm)
    frames={m:read_mode(m,seed,inp,sensor,source) for m in MODES}
    n=min(map(len,frames.values()))
    av=np.array([top.transformers for top in t[warm:n]])
    line=np.array([bool(top.failed_lines) for top in t[warm:n]])
    ranked=frames["ranked"].iloc[warm:n]
    # Exogenous thresholds computed on the full synthetic input, independent of
    # actual controller decisions. Ranked-specific near-limit selection is
    # explicitly labeled descriptive and may select favorable MPC comparisons.
    a90=float(np.quantile(a[warm:],.9))
    d90=float(np.quantile(d[warm:].real.sum(1),.9))
    conditions=make_masks(a[warm:n],d[warm:n].real.sum(1),av,line,ranked.hot.to_numpy(),a90,d90)
    rows=[]
    for group,mask in conditions.items():
        for mode,df in frames.items():
            f=df.iloc[warm:n].loc[mask]
            rows.append(dict(stratum=group,mode=mode,hours=len(f),
                 ENS=f.ens.sum(),shortage_hours=int((f.ens>1e-6).sum()),
                 peak_hot=f.hot.max(),peak_oil=f.oil.max(),
                 hours_hot_above_108=int((f.hot>108).sum()),
                 margin_violations=int(f.over_margin.sum()),
                 battery_charge=f.charge.sum(),battery_discharge=f.discharge.sum(),
                 ambient_top_decile_C=a90,demand_top_decile_MW=d90))
    result=pd.DataFrame(rows)
    topology_names=["normal_topology","transformer_outage","line_outage_no_transformer_outage"]
    fields=["hours","ENS","shortage_hours","margin_violations","battery_charge","battery_discharge"]
    for mode in MODES:
        whole=result[(result["mode"]==mode)&(result.stratum=="all_scored")][fields].to_numpy(dtype=float)[0]
        parts=result[(result["mode"]==mode)&result.stratum.isin(topology_names)][fields].sum().to_numpy(dtype=float)
        np.testing.assert_allclose(parts,whole,rtol=0,atol=1e-7)
    result.to_csv(OUT/"risk_strata.csv",index=False)
    peak_h=int(ranked.loc[ranked.hot.idxmax()].h)
    peak=[]
    for mode,df in frames.items():
        f=df.iloc[max(warm,peak_h-24):min(n,peak_h+25)]
        for r in f.itertuples():
            peak.append(dict(mode=mode,h=r.h,relative_hour=r.h-peak_h,
                       temperature=r.hot,bound_temperature=r.ctrl_hot,
                       ENS=r.ens,SOC=r.soc,charge=r.charge,discharge=r.discharge,
                       ambient_C=a[r.h],transformer_outage=not all(t[r.h].transformers),
                       line_outage=bool(t[r.h].failed_lines)))
    pd.DataFrame(peak).to_csv(OUT/"ranked_peak_matched_window.csv",index=False)
    print(result.to_string(index=False))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",choices=["saved","cache"],default="saved")
    p.add_argument("--seed",type=int,default=SEED)
    a=p.parse_args()
    analyze(a.seed,a.source)
