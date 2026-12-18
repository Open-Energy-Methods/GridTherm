"""Paired monthly sensitivity and chronological policy selection, using v050 outputs."""
from pathlib import Path
import pandas as pd
import numpy as np
from .decision_value import COSTS

def review(rows):
    g=rows.groupby(['month','method','cadence','threshold','miss_ratio'],as_index=False)[['loss','n','attempts','events']].sum()
    # Compare against a model with one historical force update but no new readings.
    ref=g.query('method=="residual" and cadence==0')[['month','threshold','miss_ratio','loss']].rename(columns={'loss':'ref_loss'})
    g=g.merge(ref,on=['month','threshold','miss_ratio']);g['benefit']=(g.ref_loss-g.loss)/g.n
    robust=g.groupby(['method','cadence','threshold','miss_ratio'],as_index=False).agg(months=('month','size'),months_improved=('benefit',lambda x:int((x>0).sum())),months_worsened=('benefit',lambda x:int((x<0).sum())),worst_month_benefit=('benefit','min'),best_month_benefit=('benefit','max'),gross_value=('benefit','mean'))
    agg=g.groupby(['method','cadence','threshold','miss_ratio'],as_index=False)[['loss','n','ref_loss','attempts']].sum();agg['break_even_vs_initial_residual']=np.where(agg.attempts>0,(agg.ref_loss-agg.loss)/agg.attempts,np.nan)
    robust=robust.merge(agg[['method','cadence','threshold','miss_ratio','break_even_vs_initial_residual']],on=['method','cadence','threshold','miss_ratio'])
    records=[]
    for (threshold,ratio),d in g.groupby(['threshold','miss_ratio']):
        for cost in COSTS:
            for month in sorted(d.month.unique())[1:]:
                history=d[d.month<month].groupby(['method','cadence'],as_index=False)[['loss','n','attempts']].sum();history['value']=(history.loss+cost*history.attempts)/history.n
                best=history.sort_values(['value','attempts','method','cadence']).iloc[0];cur=d[(d.month==month)&(d.method==best.method)&(d.cadence==best.cadence)].iloc[0]
                ref=d[(d.month==month)&(d.method=='residual')&(d.cadence==0)].iloc[0]
                records.append(dict(threshold=threshold,miss_ratio=ratio,cost=cost,month=month,method=best.method,cadence=best.cadence,n=cur.n,loss=cur.loss,attempts=cur.attempts,total=cur.loss+cost*cur.attempts,ref_loss=ref.loss))
    seq=pd.DataFrame(records);summary=seq.groupby(['threshold','miss_ratio','cost'],as_index=False)[['n','loss','attempts','total','ref_loss']].sum();summary['total_per_hour']=summary.total/summary.n;summary['reference_per_hour']=summary.ref_loss/summary.n
    return g,robust,seq,summary

def main():
    out=Path('results/v050');g,r,s,t=review(pd.read_csv(out/'monitoring_folds.csv'))
    for name,v in [('monthly_comparison',g),('monthly_robustness',r),('chronological_policy',s),('chronological_policy_summary',t)]:v.to_csv(out/(name+'.csv'),index=False)
    print(r.query('threshold==260 and miss_ratio==5 and method=="residual"').to_string(index=False));print(t.query('threshold==260 and miss_ratio==5').to_string(index=False))
if __name__=='__main__':main()
