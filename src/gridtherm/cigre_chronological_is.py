"""Finite-horizon conditional path sampling for shared-weather CIGRE adequacy.
The target law matches v0.6.9 shared_weather (all assets initially up,
stationary weather, 720 h warm-up). Conditioning only on the two-transformer
outage count leaves the conditional line and Gaussian-input laws unchanged.
Fixed strata use ordinary likelihood weights, not self-normalization.
"""
from pathlib import Path
import argparse,json,time
import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import t as student_t
from .cigre_reliability_refine import (HOURS,WARM,DEMAND,PV,WIND,transitions,outages,
                                      matrices,simulate69,run69)
from .cigre_reliability_markov_exact import chains

SEED_IS=701032

def path_model():
    P,event=chains()['shared_weather']; pi=np.zeros(8);pi[0]=.9;pi[4]=.1
    return P,event,pi

def backward(P,event,hours,warm,threshold):
    """H[t,k,x] = P(at least k further scored event hours | X_t=x), including t."""
    if hours<1 or warm<0 or not 1<=threshold<=hours:raise ValueError('invalid horizon/threshold')
    n=hours+warm;H=np.zeros((n,threshold+1,len(P)));H[:,0]=1.
    H[-1,1]=event
    for j in range(n-2,-1,-1):
        a=H[j+1]@P.T
        H[j,1:]=a[1:]
        if j>=warm:H[j,1:,event]=a[:-1,event].T
    return H

@njit(cache=True)
def categorical(weights,u):
    target=u*weights.sum();s=0.
    for i in range(len(weights)):
        s+=weights[i]
        if target<s:return i
    for i in range(len(weights)-1,-1,-1):
        if weights[i]>0:return i
    return -1

@njit(cache=True)
def draw_path(P,event,pi,H,warm,threshold,u,stratum):
    # stratum -1 target, 0 complement, 1 rare event; draw conditional with Doob transform.
    n=len(u);x=np.empty(n,np.int64);k=threshold
    w=pi.copy()
    if stratum==1:w*=H[0,k]
    elif stratum==0:w*=1-H[0,k]
    x[0]=categorical(w,u[0]);loglr=0.
    if x[0]<0:raise ValueError('empty initial conditional law')
    loglr=np.log(pi[x[0]])-np.log(w[x[0]]/w.sum())
    for j in range(1,n):
        if j-1>=warm and event[x[j-1]]:k=max(0,k-1)
        w=P[x[j-1]].copy()
        if stratum==1:w*=H[j,k]
        elif stratum==0:w*=1-H[j,k]
        x[j]=categorical(w,u[j])
        if x[j]<0:raise ValueError('empty transition law')
        loglr+=np.log(P[x[j-1],x[j]])-np.log(w[x[j]]/w.sum())
    return x,loglr

@njit(cache=True)
def count_experiment(P,event,pi,H,warm,threshold,uniforms,stratum):
    out=np.empty((len(uniforms),2))
    for i in range(len(uniforms)):
        x,lr=draw_path(P,event,pi,H,warm,threshold,uniforms[i],stratum)
        out[i,0]=event[x[warm:]].sum();out[i,1]=lr
    return out

def trajectory_is(rep,stratum,threshold=24,hours=HOURS,warm=WARM):
    P,event,pi=path_model();H=backward(P,event,hours,warm,threshold)
    rng=np.random.default_rng(np.random.SeedSequence([SEED_IS,rep,stratum+1]));n=hours+warm
    path,lr=draw_path(P,event,pi,H,warm,threshold,rng.random(n),stratum)
    weather=(path//4).astype(np.int8);d=outages(rng.random((n,17)),np.tile(weather[:,None],(1,17)),transitions()[0]);d[:,0]=(path//2)%2;d[:,1]=path%2
    err=rng.normal(size=(n,4));t=np.arange(-warm,hours);hod=t%24;season=np.cos(2*np.pi*(t-24*200)/HOURS)
    amb=12+16*season+3*np.cos(2*np.pi*(hod-15)/24)+weather*np.where(season<0,-5.,5.)+.6*err[:,0]
    factor=.52+.22*np.exp(-((hod-8)/3)**2)+.43*np.exp(-((hod-18)/4)**2)+.004*np.maximum(12-amb,0)+.005*np.maximum(amb-24,0)+.045*weather+.015*err[:,1]
    load=np.maximum(factor[:,None]*(1+.02*err[:,2,None]),.1)*DEMAND[None,:]
    pv=np.maximum(0,np.sin(np.pi*(hod-6)/12))*np.clip(.65+.2*season-.25*weather+.12*err[:,2],0,1)
    wind=np.clip(.45+.25*weather+.18*np.sin(t*2*np.pi/79)+.14*err[:,3],0,1);renew=pv[:,None]*PV+wind[:,None]*WIND
    codes=d.astype(np.int64)@(1<<np.arange(17));p=float(pi@H[0,threshold]);count=int(event[path[warm:]].sum())
    if stratum>=0:
        assert (count>=threshold)==bool(stratum)
        assert abs(lr-np.log(p if stratum else 1-p))<1e-8
    return amb,load,renew,codes,d,p,lr,count

def run_is(rep,stratum,threshold=24,hours=HOURS,warm=WARM):
    a,d,r,codes,down,p,lr,count=trajectory_is(rep,stratum,threshold,hours,warm)
    out,s=simulate69(a,d,r,*matrices(codes),True,True,np.array([4,9]),warm,0.,0,0.,True,True)
    if out[:,9].sum():raise RuntimeError('physical violation')
    ens=out[:,0];event=ens>1e-6
    return dict(rep=rep,stratum=stratum,threshold=threshold,p=p,log_lr=lr,weight=np.exp(lr),both_down=count,eens=ens.sum(),lole=event.sum(),max_hour_ens=ens.max(),peak_oil=out[:,1].max(),peak_hot=out[:,2].max(),violations=int(out[:,9].sum()))

def stratified(rows,metrics=('eens','lole','both_down')):
    p=rows.p.iloc[0];records=[]
    for metric in metrics:
        x=rows.loc[rows.stratum==0,metric].to_numpy();y=rows.loc[rows.stratum==1,metric].to_numpy()
        if min(len(x),len(y))<2:raise ValueError('need both strata')
        vx=(1-p)**2*x.var(ddof=1)/len(x);vy=p*p*y.var(ddof=1)/len(y);v=vx+vy;df=v*v/(vx*vx/(len(x)-1)+vy*vy/(len(y)-1)) if v else np.inf
        mean=(1-p)*x.mean()+p*y.mean();se=np.sqrt(v);half=student_t.ppf(.975,df)*se
        records.append(dict(metric=metric,n0=len(x),n1=len(y),prob=p,mean0=x.mean(),mean1=y.mean(),estimate=mean,se=se,low=mean-half,high=mean+half,df=df))
    return pd.DataFrame(records)

def main():
    from concurrent.futures import ProcessPoolExecutor,as_completed
    parser=argparse.ArgumentParser();parser.add_argument('--per-stratum',type=int,default=8);parser.add_argument('--years',type=int,default=32);parser.add_argument('--workers',type=int,default=3);parser.add_argument('--out',default='results/v070b');args=parser.parse_args();dest=Path(args.out);dest.mkdir(parents=True,exist_ok=True)
    # compile before fork, exact finite probability and log-likelihood validation.
    P,event,pi=path_model();H=backward(P,event,HOURS,WARM,24);p=float(pi@H[0,24]);print('exact finite rare-event probability',p,flush=True)
    rng=np.random.default_rng(SEED_IS);counts=[]
    for st,n in [(-1,2000),(0,1000),(1,1000)]:
        vals=[]
        for start in range(0,n,100):vals.append(count_experiment(P,event,pi,H,WARM,24,rng.random((min(100,n-start),HOURS+WARM)),st))
        v=np.vstack(vals);counts.append(pd.DataFrame(dict(stratum=st,both_down=v[:,0],log_lr=v[:,1])))
    pd.concat(counts).to_csv(dest/'count_paths.csv',index=False)
    # Reuse only unchanged original reference data; append independent replicate IDs.
    old=pd.read_csv('results/v069/weather_annual.csv');base=old[old['mode'].isin(['matched_constant','shared_weather'])].copy();rows=base.to_dict('records');isrows=[];start=time.time()
    jobs=[(i,st) for st in (0,1) for i in range(args.per_stratum)]
    extra=[(i,m,'storage_PQ') for i in range(16,args.years) for m in ['matched_constant','shared_weather']]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs={pool.submit(run_is,*j):('is',j) for j in jobs};fs.update({pool.submit(run69,*j):('ordinary',j) for j in extra})
        for f in as_completed(fs):
            kind,j=fs[f];value=f.result()
            if kind=='is':isrows.append(value);pd.DataFrame(isrows).sort_values(['stratum','rep']).to_csv(dest/'conditional_annual.csv',index=False)
            else:rows.append(value[0]);pd.DataFrame(rows).sort_values(['mode','rep']).to_csv(dest/'ordinary_annual.csv',index=False)
            print(kind,j,'elapsed',round(time.time()-start,1),flush=True)
    df=pd.DataFrame(rows);df.sort_values(['mode','rep']).to_csv(dest/'ordinary_annual.csv',index=False);stratified(pd.DataFrame(isrows)).to_csv(dest/'stratified_estimates.csv',index=False)
    pivot=df.pivot(index='rep',columns='mode',values='eens');r=[]
    for n in (4,8,16,24,32,64,128):
        if n>len(pivot):continue
        x=pivot.loc[pivot.index<n];d=x.shared_weather-x.matched_constant;m=d.mean();se=d.std(ddof=1)/np.sqrt(n);half=student_t.ppf(.975,n-1)*se;r.append(dict(n=n,constant=x.matched_constant.mean(),shared=x.shared_weather.mean(),difference=m,se=se,low=m-half,high=m+half))
    pd.DataFrame(r).to_csv(dest/'convergence.csv',index=False)
    (dest/'metadata.json').write_text(json.dumps(dict(seed=SEED_IS,threshold=24,exact_event_probability=p,warm=WARM,hours=HOURS,conditional_runs=len(isrows),new_ordinary_runs=len(extra),reference_commit='26ee8aebbdf32ec9abd4e377048ee882a2ff183e'),indent=2)+'\n')
if __name__=='__main__':main()
