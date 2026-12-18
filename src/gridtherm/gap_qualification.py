"""Causal outage prediction and two-sided Gaussian bridge; real gaps remain unverified."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .data import load
from .reduction import design
from .uncertainty import hours,state_filter,interval_metrics
Z90=1.6448536269514722
DURATIONS=(1,6,24,72,168,336,390)

def bridge(m0,P0,h,phi,q,r,right_value=None):
    """m0,P0: latent prior at h[0]. Last h is right boundary, not a scored target."""
    dt=h-h[0];f=phi**dt;m=f*m0;P=f*f*P0+q*(dt if phi==1 else (1-f*f)/(1-phi**2));v=P+r
    if right_value is not None:
        cross=P*phi**(h[-1]-h);m=m+cross*(right_value-m[-1])/v[-1];v=v-cross**2/v[-1]
    return m[:-1],v[:-1]

def windows(h,y,mask,length):
    # Deterministic disjoint windows; observed left/right endpoints within evaluation block.
    out=[];last=-1
    for s in np.flatnonzero(mask):
        e=s+length
        if s<1 or e>=len(h) or s<last or not mask[s-1] or not mask[e] or h[e]-h[s-1]!=length+1 or not np.isfinite(y[s-1:e+1]).all():continue
        out.append((s,e));last=e+1
    return out

def main():
    out=Path('results/v042');a,_,_=load('data/raw');y=a.clamp_kn.to_numpy();h=hours(a.index);d=json.loads(Path('results/v030/diagnostics.json').read_text())['force'];p=d['parameters'][d['selected']];base=design(a,'lag_two_oil',p['tau_h'])@p['coefficients'];res=y-base;fits=json.loads(Path('results/v040/diagnostics.json').read_text())['state_fits'];prior={}
    for kind in ['ou','rw']:
        phi,q,r=[fits[kind][k] for k in ['phi','q','r']];m,v=state_filter(res,h,np.isfinite(y),phi,q,r);prior[kind]=(phi,q,r,m,v)
    rows=[]
    for split,mask in [('calibration',(a.index>=pd.Timestamp('2024-07-01'))&(a.index<pd.Timestamp('2024-10-01'))),('evaluation',a.index>=pd.Timestamp('2024-10-01'))]:
        for length in DURATIONS:
            for s,e in windows(h,y,mask,length):
                for kind,(phi,q,r,m,v) in prior.items():
                    for mode in ['causal','smoothing']:
                        mu,var=bridge(m[s],v[s]-r,h[s:e+1],phi,q,r,res[e] if mode=='smoothing' else None);sd=np.sqrt(var)
                        for k in range(s,e):rows.append(dict(split=split,length=length,start=str(a.index[s]),timestamp=str(a.index[k]),kind=kind,mode=mode,observed=y[k],mean=base[k]+mu[k-s],sd=sd[k-s]))
    d=pd.DataFrame(rows);d['z']=abs(d.observed-d['mean'])/d.sd;cal=d[d.split=='calibration'].groupby(['length','kind','mode']).agg(scale=('z',lambda x:np.quantile(x,.9,method='higher')),cal_windows=('start','nunique')).reset_index();d=d.merge(cal,on=['length','kind','mode']);d.to_csv(out/'gap_blocked_predictions.csv',index=False);summary=[]
    for key,g in d[d.split=='evaluation'].groupby(['length','kind','mode']):
        for mode,scale in [('raw',Z90),('calibrated',g.scale.to_numpy())]:
            mu=g['mean'].to_numpy();sd=g.sd.to_numpy();summary.append(dict(zip(['length','kind','mode'],key),calibration=mode,windows=g.start.nunique(),calibration_windows=g.cal_windows.iloc[0],**interval_metrics(g.observed.to_numpy(),mu,mu-scale*sd,mu+scale*sd)))
    pd.DataFrame(summary).to_csv(out/'gap_blocked_metrics.csv',index=False)
    # Genuine missing observations: state estimate only; use both endpoints when available. No imputed truth.
    real=[];missing=~np.isfinite(y);starts=np.flatnonzero(missing&~np.r_[False,missing[:-1]]);ends=np.flatnonzero(missing&~np.r_[missing[1:],False])+1
    for s,e in zip(starts,ends):
        for kind,(phi,q,r,m,v) in prior.items():
            if e<len(y):
                mu,var=bridge(m[s],v[s]-r,h[s:e+1],phi,q,r,res[e]);mode='smoothing'
            else:mu=m[s:e];var=v[s:e];mode='causal'
            for k in range(s,e):real.append(dict(timestamp=str(a.index[k]),gap_start=str(a.index[s]),gap_records=e-s,elapsed_gap_h=h[e-1]-h[s]+1,kind=kind,mode=mode,estimate=base[k]+mu[k-s],lo90=base[k]+mu[k-s]-Z90*np.sqrt(var[k-s]),hi90=base[k]+mu[k-s]+Z90*np.sqrt(var[k-s]),evidence='unverified reconstruction; conditional plug-in interval'))
    pd.DataFrame(real).to_csv(out/'historical_gap_estimates.csv',index=False);print('real missing records',missing.sum(),'gap runs',len(starts),'estimates',len(real));print(pd.DataFrame(summary).query("kind=='rw' and calibration=='calibrated'").to_string(index=False))
if __name__=='__main__':main()
