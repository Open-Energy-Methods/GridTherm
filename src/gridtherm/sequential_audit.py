"""Synthetic controlled-sensing benchmark and evaluation calibration audit."""
from pathlib import Path
import numpy as np
import pandas as pd
from .sequential_dp import BeliefDP

def synthetic(n=10000,seed=521):
    m=BeliefDP(.135,.664,5,step=1,span=40,max_age=168);H=72;cost=.1
    table,V=m.solve(H,cost);start_age,start_mean=m.indices(5,24)
    expected=V[start_age,start_mean,0];rng=np.random.default_rng(seed)
    # Common random numbers, transitions sampled from the quantised belief MDP.
    availability=rng.random((H,n));innovation=rng.random((H,n));cdf=m.K.cumsum(axis=2);cdf[:,:,-1]=1.
    rows=[]
    for policy in ('dp','fixed_1','fixed_6','fixed_24','fixed_0'):
        age=np.full(n,start_age);mean=np.full(n,start_mean);loss=np.zeros(n);attempts=np.zeros(n,int)
        for i in range(H):
            if policy=='dp':buy=table[H-i,age,mean,0]
            else:
                cadence=int(policy.split('_')[1]);buy=np.full(n,cadence>0 and i%cadence==0)
            loss+=m.risk[age,mean]+cost*buy;attempts+=buy
            success=buy&(availability[i]<m.availability);a=age[success];g=mean[success]
            # Inverse CDF samples; terminal risk is evaluated before buying.
            if success.any():mean[success]=np.sum(cdf[a,g]<innovation[i,success,None],axis=1)
            age=np.minimum(age+1,m.age-1);age[success]=0
        se=float(loss.std(ddof=1)/np.sqrt(n));rows.append(dict(policy=policy,n=n,mean_loss=loss.mean(),mc_se=se,ci_low=loss.mean()-1.96*se,ci_high=loss.mean()+1.96*se,mean_attempts=attempts.mean(),bellman_value=expected if policy=='dp' else np.nan))
    return pd.DataFrame(rows)

def calibration(traces):
    z=traces[(traces.case=='nominal')&traces.truth.notna()].copy();z['month']=pd.to_datetime(z.timestamp).dt.to_period('M').astype(str);rows=[]
    for (policy,month),g in z.groupby(['policy','month']):
        event=(g.truth<260).to_numpy()
        for col in ('p','p_empirical'):
            p=g[col].to_numpy();bins=np.minimum((p*10).astype(int),9);ece=sum(abs(p[bins==b].mean()-event[bins==b].mean())*np.mean(bins==b) for b in np.unique(bins))
            rows.append(dict(policy=policy,month=month,probability=col,n=len(g),event_rate=event.mean(),mean_probability=p.mean(),calibration_bias=p.mean()-event.mean(),ece_10=ece,brier=np.mean((p-event)**2)))
    return pd.DataFrame(rows)

def main():
    out=Path('results/v052');s=synthetic();s.to_csv(out/'synthetic_bellman.csv',index=False);calibration(pd.read_csv(out/'traces.csv')).to_csv(out/'calibration_drift.csv',index=False);print(s.to_string(index=False))
if __name__=='__main__':main()
