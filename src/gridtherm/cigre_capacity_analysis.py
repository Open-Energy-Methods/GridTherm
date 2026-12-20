"""Paired risk crossing diagnostics. Preserve nonmonotonic and unbracketed results."""
from pathlib import Path
import numpy as np
import pandas as pd
from .cigre_capacity_pilot import crossing
from concurrent.futures import ProcessPoolExecutor,as_completed
from .cigre_reliability_refine import run69

def paired_cross(x,values,target,increasing,draws=2000,seed=7004):
    x=np.asarray(x);v=np.asarray(values);target=np.asarray(target)
    if v.shape!=(len(target),len(x)) or len(target)<2:raise ValueError('paired shape')
    y=v.mean(0);t=target.mean();value,status=crossing(x,y,t,increasing)
    oriented=(y-t)*(1 if increasing else -1);bracket=[np.nan,np.nan]
    if status in ('interpolated','exact'):
        k=np.flatnonzero(oriented>=-1e-9)[0];bracket=[float(x[max(0,k-1)]),float(x[k])]
    rng=np.random.default_rng(seed);boot=[];counts={}
    for _ in range(draws):
        j=rng.integers(0,len(v),len(v));z,s=crossing(x,v[j].mean(0),target[j].mean(),increasing);counts[s]=counts.get(s,0)+1
        if np.isfinite(z):boot.append(z)
    return dict(value_mw=value,status=status,bracket_low=bracket[0],bracket_high=bracket[1],target=t,minimum=float(y.min()),maximum=float(y.max()),valid_fraction=len(boot)/draws,conditional_low=float(np.quantile(boot,.025)) if boot else np.nan,conditional_high=float(np.quantile(boot,.975)) if boot else np.nan,years=len(v),nonmonotone_boot_fraction=counts.get('nonmonotone',0)/draws)

def elcc_task(rep,mode,bus,level):
    row,_=run69(rep,mode,'storage_PQ',extra=level,bus_extra=bus-1);return dict(row,bus=bus,mw=level,kind='ELCC')

def main():
    import argparse,time
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('results/v070d'));p.add_argument('--workers',type=int,default=4);p.add_argument('--run-extra',action='store_true');p.add_argument('--refine-grid',action='store_true');a=p.parse_args();d=a.out
    if a.run_extra:
        jobs=[(rep,'shared_weather',12,l) for rep in range(4) for l in (.25,.5,1.,2.,4.)];rows=[];start=time.time()
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            fs={pool.submit(elcc_task,*j):j for j in jobs}
            for f in as_completed(fs):
                rows.append(f.result());pd.DataFrame(rows).sort_values(['rep','bus','mw']).to_csv(d/'cigre_extra_elcc.csv',index=False);print('ELCC',len(rows),len(jobs),round(time.time()-start,1),flush=True)
    if a.refine_grid:
        jobs=[(rep,'shared_weather',bus,l) for rep in range(4) for bus,levels in ((1,(2.5,3.)),(10,(.9,.95)),(12,(6.,8.))) for l in levels];rows=[];start=time.time()
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            fs={pool.submit(elcc_task,*j):j for j in jobs}
            for f in as_completed(fs):
                rows.append(f.result());pd.DataFrame(rows).sort_values(['rep','bus','mw']).to_csv(d/'cigre_refined_elcc.csv',index=False);print('refined ELCC',len(rows),len(jobs),round(time.time()-start,1),flush=True)
    s=pd.read_csv(d/'cigre_storage_annual.csv');b=pd.read_csv(d/'cigre_backup_annual.csv');old=pd.read_csv('results/v069/capacity_annual.csv');extra=d/'cigre_extra_elcc.csv'
    if extra.exists():old=pd.concat([old,pd.read_csv(extra)],ignore_index=True)
    if (d/'cigre_refined_elcc.csv').exists():old=pd.concat([old,pd.read_csv(d/'cigre_refined_elcc.csv')],ignore_index=True)
    crosses=[];curves=[]
    for (mode,bus,scope),g in b.groupby(['mode','bus','scope']):
        for metric in ('eens','lole'):
            v=g.pivot(index='rep',columns='mw',values=metric);t=s[(s['mode']==mode)&(s.config=='nominal')].set_index('rep').loc[v.index,metric]
            # LOLE is a step metric in hours: do not imply continuous exact equality.
            q=paired_cross(v.columns,v.to_numpy(),t,False);crosses.append(dict(mode=mode,bus=bus,kind=scope,metric=metric,**q))
            curves.extend(dict(mode=mode,bus=bus,kind=scope,metric=metric,mw=x,risk=y,target=t.mean()) for x,y in v.mean().items())
    for (mode,bus,kind),g in old.groupby(['mode','bus','kind']):
        for metric in ('eens','lole'):
            base='nominal' if kind=='ELCC' else 'no_storage';ref='no_storage' if kind=='ELCC' else 'nominal';bb=s[(s['mode']==mode)&(s.config==base)].assign(mw=0.);t=s[(s['mode']==mode)&(s.config==ref)].set_index('rep')[metric];v=pd.concat([g,bb]).pivot(index='rep',columns='mw',values=metric);t=t.loc[v.index]
            q=paired_cross(v.columns,v.to_numpy(),t,kind=='ELCC');crosses.append(dict(mode=mode,bus=bus,kind=kind,metric=metric,**q));curves.extend(dict(mode=mode,bus=bus,kind=kind,metric=metric,mw=x,risk=y,target=t.mean()) for x,y in v.mean().items())
            if kind=='firm_local_offset':
                # Nameplate menus: select a fixed predeclared operating cap on the
                # same ensemble, not clairvoyant per-year best. In-sample only.
                mu=v.mean().to_numpy();idx=[int(np.argmin(mu[:i+1])) for i in range(len(mu))];envelope=v.to_numpy()[:,idx];q=paired_cross(v.columns,envelope,t,False);crosses.append(dict(mode=mode,bus=bus,kind='fixed_cap_menu_in_sample',metric=metric,**q));curves.extend(dict(mode=mode,bus=bus,kind='fixed_cap_menu_in_sample',metric=metric,mw=x,risk=y,target=t.mean()) for x,y in zip(v.columns,envelope.mean(0)))
    pd.DataFrame(crosses).to_csv(d/'cigre_crossings.csv',index=False);pd.DataFrame(curves).to_csv(d/'cigre_curves.csv',index=False)
    print(pd.DataFrame(crosses).query("metric=='eens'").to_string(index=False),flush=True)
if __name__=='__main__':main()
