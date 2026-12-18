"""Randomly withheld contiguous observed gaps, fixed v0.3/v0.4 models. Retrospective only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .data import load,metrics
from .reduction import design
from .uncertainty import hours,state_filter,interval_metrics

def main():
    out=Path('results/v041');a,_,_=load('data/raw');y=a.clamp_kn.to_numpy();h=hours(a.index);d=json.loads(Path('results/v030/diagnostics.json').read_text())['force'];p=d['parameters'][d['selected']];base=design(a,'lag_two_oil',p['tau_h'])@p['coefficients'];res=y-base;fits=json.loads(Path('results/v040/diagnostics.json').read_text())['state_fits'];rng=np.random.default_rng(4119);rows=[];cases=[]
    for length in [1,6,24,72,168,336,390]:
        eligible=np.array([i for i in range(1,len(y)-length) if a.index[i]>=pd.Timestamp('2024-07-01') and np.isfinite(y[i-1:i+length+1]).all() and h[i+length]-h[i-1]==length+1]);starts=rng.choice(eligible,min(30,len(eligible)),replace=False)
        for start in starts:
            stop=start+length;sl=slice(start,stop);cases.append(dict(length_h=length,start=str(a.index[start]),end=str(a.index[stop-1]),eligible=len(eligible)));obs=np.isfinite(y[:stop]);obs[start:]=False
            for kind in ['ou','rw']:
                pars=[fits[kind][k] for k in ['phi','q','r']];m,v=state_filter(res[:stop],h[:stop],obs,*pars);pred=base[sl]+m[sl];sd=np.sqrt(v[sl]);rows.append(dict(length_h=length,start=str(a.index[start]),method=kind,**interval_metrics(y[sl],pred,pred-1.6448536*sd,pred+1.6448536*sd)))
            for kind,pred in [('last_residual',base[sl]+res[start-1]),('two_sided_interpolation',base[sl]+np.linspace(res[start-1],res[stop],length+2)[1:-1]),('fixed',base[sl])]:rows.append(dict(length_h=length,start=str(a.index[start]),method=kind,**metrics(pred,y[sl])))
    r=pd.DataFrame(rows);r.to_csv(out/'gap_cases.csv',index=False);pd.DataFrame(cases).to_csv(out/'gap_manifest.csv',index=False);s=r.groupby(['length_h','method']).agg(cases=('rmse','size'),mean_case_rmse=('rmse','mean'),mean_coverage=('coverage90','mean'),mean_width=('width90','mean')).reset_index();s.to_csv(out/'gap_summary.csv',index=False);print(s.to_string(index=False))
if __name__=='__main__':main()
