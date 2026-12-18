"""Annual-block uncertainty for rare topology and event severity statistics."""
from pathlib import Path
import numpy as np
import pandas as pd
from . import reliability as r

def run(out='results/v064'):
    out=Path(out);a=pd.read_csv('results/v063/availability.csv');w=pd.read_csv(out/'weather_annual.csv');d=w[w['mode']=='shared_detached'].rename(columns={'down_stress':'outage_stress'});a=pd.concat([a,d[['year','mode','double_down','outage_stress']]],ignore_index=True);_,marg=r.matched_transitions();states,P=r.joint_matrix();pi=r.stationary(P);exact_shared=pi@(states[:,1]*states[:,2]);exact_ind=marg[0,0]*marg[1,0];rows=[]
    rng=np.random.default_rng(642)
    for mode,g in a.groupby('mode'):
        g=g.sort_values('year');v=g.double_down.to_numpy();exact=exact_shared if mode.startswith('shared') else exact_ind
        for n in (16,32,64,128):
            if n>len(v):continue
            x=v[:n];bs=x[rng.integers(0,n,(2000,n))].mean(1);lo,hi=np.quantile(bs,[.025,.975]);rows.append(dict(mode=mode,years=n,exact=exact,estimated=x.mean(),bootstrap_lo=lo,bootstrap_hi=hi,years_with_double_outage=int(np.sum(x>0)),double_down_hours=round(x.sum()*r.HOURS)))
    pd.DataFrame(rows).to_csv(out/'rare_topology_convergence.csv',index=False)
    e=pd.read_csv('results/v063/events.csv');e=e[e.policy=='thermal_storage_shift'];rows=[]
    for mode,g in e.groupby('mode'):
        blocks=[g[g.year==i].severity_mwh.to_numpy() for i in range(128)];all_events=np.concatenate(blocks);boot=[]
        for _ in range(1000):
            y=np.concatenate([blocks[i] for i in rng.integers(0,128,128)]);boot.append(np.quantile(y,[.95,.99]))
        for j,q in enumerate([.95,.99]):
            lo,hi=np.quantile(np.array(boot)[:,j],[.025,.975]);rows.append(dict(mode=mode,quantile=q,events=len(all_events),severity_mwh=np.quantile(all_events,q),bootstrap_lo=lo,bootstrap_hi=hi))
    pd.DataFrame(rows).to_csv(out/'tail_severity.csv',index=False)
if __name__=='__main__':run()
