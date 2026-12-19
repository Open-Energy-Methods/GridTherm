"""Paired dispatch-policy sensitivity and locational capacity pilot; no extrapolation."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import argparse,json,time
import numpy as np
import pandas as pd
from .cigre_reliability import run,POLICIES,HOURS
MODE='shared_weather'

def jobs(rep):
    rows=[]
    for pol in POLICIES:
        rows.append(run(rep,MODE,pol,refine=True)[-1])
    # Locational ELCC: additional constant load at an explicitly designated bus.
    # Reference = thermal + renewables without batteries. Storage original compared.
    for bus in (0,9,11):
        for extra in (.25,.5,1.,2.,4.):
            rows.append(run(rep,MODE,'storage_original',extra=extra,bus_extra=bus,refine=True)[-1])
    # Grid-dependent local load-offset comparator, capped at local demand, no island supply. Match original storage EENS.
    for bus in (0,9,11):
        for firm in (.25,.5,1.,2.,4.):
            rows.append(run(rep,MODE,'thermal_der',bus_extra=bus,firm=firm,refine=True)[-1])
    return rows

def crossing(x,y,target,increasing):
    x=np.asarray(x);y=np.asarray(y);z=(y-target)*(1 if increasing else -1)
    if np.any(np.diff(z)<-1e-7):return np.nan,'nonmonotone'
    if z[0]>1e-9 or z[-1]<-1e-9:return np.nan,'unbracketed'
    if abs(z[0])<1e-9:return float(x[0]),'exact'
    i=np.flatnonzero(z>=0)[0];return float(x[i-1]+(x[i]-x[i-1])*(-z[i-1])/(z[i]-z[i-1])),'interpolated'

def summarise(df):
    base=df[(df.extra==0)&(df.firm==0)];curves=[];cross=[]
    for bus in (1,10,12):
        for typ,pol,target,inc in [('ELCC','storage_original','thermal_der',True),('firm_local_offset','thermal_der','storage_original',False)]:
            var='extra' if inc else 'firm';other='firm' if inc else 'extra';b=base[base.policy==pol];t=base[base.policy==target].set_index('rep');z=pd.concat([b.assign(bus=bus),df[(df.bus==bus)&(df[var]>0)&(df[other]==0)&(df.policy==pol)]]);p=z.pivot(index='rep',columns=var,values='eens').sort_index();x=p.columns.to_numpy();y=p.mean().to_numpy();t=t.loc[p.index,'eens'].to_numpy();tar=t.mean();value,status=crossing(x,y,tar,inc)
            for a,b0 in zip(x,y):curves.append(dict(kind=typ,bus=bus,mw=a,eens=b0,target=tar))
            # Paired nonparametric resampling; record fraction of bracketed samples.
            rng=np.random.default_rng(6801);boot=[]
            for _ in range(1000):
                j=rng.integers(0,len(t),len(t));v,_=crossing(x,p.to_numpy()[j].mean(0),t[j].mean(),inc)
                if np.isfinite(v):boot.append(v)
            cross.append(dict(kind=typ,bus=bus,value_mw=value,status=status,bootstrap_bracket_fraction=len(boot)/1000,conditional_low=np.quantile(boot,.025) if boot else np.nan,conditional_high=np.quantile(boot,.975) if boot else np.nan))
    return pd.DataFrame(curves),pd.DataFrame(cross)

def main():
    p=argparse.ArgumentParser();p.add_argument('--years',type=int,default=4);p.add_argument('--workers',type=int,default=3);p.add_argument('--out',default='results/v068');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);start=time.time();rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        fs={pool.submit(jobs,r):r for r in range(a.years)}
        for f in as_completed(fs):rows+=f.result();print('capacity year',fs[f],'seconds',round(time.time()-start,1),flush=True);pd.DataFrame(rows).sort_values(['rep','policy','bus','extra','firm']).to_csv(out/'capacity_annual.csv',index=False)
    df=pd.DataFrame(rows);curves,cross=summarise(df);curves.to_csv(out/'capacity_curves.csv',index=False);cross.to_csv(out/'capacity_crossings.csv',index=False);print(cross.to_string(index=False),flush=True)
if __name__=='__main__':main()
