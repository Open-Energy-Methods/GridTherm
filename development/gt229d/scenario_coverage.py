"""Exogenous scenario coverage (not an estimate of remaining MPC performance)."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
OUT = Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"gt229"))
from audit import case_inputs,SEED


def count_coverage(labels, masks, completed):
    labels=np.asarray(labels)
    n=len(labels)
    if not 0<=completed<=n:
        raise ValueError("coverage outside input horizon")
    out=[]
    for group,mask in masks.items():
        mask=np.asarray(mask,dtype=bool)
        if mask.shape!=(n,):
            raise ValueError("misaligned input mask")
        for label in sorted(set(labels)):
            selected=(labels==label)&mask
            full=int(selected.sum())
            done=int(selected[:completed].sum())
            out.append(dict(period=label,stratum=group,total_hours=full,
                            completed_hours=done,remaining_hours=full-done,
                            fraction_completed=done/full if full else np.nan))
    return pd.DataFrame(out)


def analyze():
    d,g,t,a,c,warm=case_inputs("annual","full",SEED)
    summary=pd.read_csv(OUT.parent/"gt229"/"summary.csv")
    assert summary.matched_hours.nunique()==1
    completed=int(summary.matched_hours.iloc[0])-warm
    assert summary.hours.eq(completed).all()
    av=np.array([top.transformers for top in t[warm:]])
    line=np.array([bool(top.failed_lines) for top in t[warm:]])
    normal=av.all(1)&~line
    transformer=(~av).any(1)
    line_only=av.all(1)&line
    assert np.all(normal.astype(int)+transformer.astype(int)+line_only.astype(int)==1)
    demand=d[warm:].real.sum(1)
    masks=dict(all_hours=np.ones(len(demand),dtype=bool),normal=normal,
               transformer_outage=transformer,line_only_outage=line_only,
               ambient_top_decile=a[warm:]>=np.quantile(a[warm:],.9),
               demand_top_decile=demand>=np.quantile(demand,.9))
    month=(pd.Timestamp("2001-01-01")+pd.to_timedelta(np.arange(len(demand)),unit="h")).month
    monthly=count_coverage(month,masks,completed)
    annual=count_coverage(np.repeat("full_input",len(demand)),masks,completed)
    assert monthly.groupby("stratum").remaining_hours.sum().to_dict()==annual.set_index("stratum").remaining_hours.to_dict()
    monthly.to_csv(OUT/"input_coverage_monthly.csv",index=False)
    annual.to_csv(OUT/"input_coverage_total.csv",index=False)
    print(annual.to_string(index=False))


if __name__=="__main__":
    analyze()
