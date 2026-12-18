"""Grid refinement, prior sensitivity and simulation-based calibration."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kstest
from .bayes_force import posterior,draws,predict
from .uncertainty import hours,interval_metrics
from .reduction import design
from .data import load
NAMES=['tau_h','decay_h','q_over_r','offset','winding_gain','structure_gain','measurement_variance']

def axes(level):
    if level=='sbc':return np.geomspace(6,96,4),np.r_[np.geomspace(48,4320,4),np.inf],np.geomspace(.1,100,5)
    n,m={'coarse':(9,13),'fine':(17,25)}[level]
    return np.geomspace(.5,768,n),np.r_[np.geomspace(6,17280,n),np.inf],np.geomspace(.001,1e5,m)

def prior_sim(h,X,decay,ratio,beta,r,rng):
    phi=np.exp(-1/decay); P=r*(100 if phi==1 else ratio/(1-phi**2)); d=rng.normal()*np.sqrt(P); y=np.empty(len(h))
    for i in range(len(h)):
        if i:
            dt=h[i]-h[i-1]; f=phi**dt;d=f*d+rng.normal()*np.sqrt(r*ratio*(dt if phi==1 else (1-f*f)/(1-phi**2)))
        y[i]=X[i]@beta+d+rng.normal()*np.sqrt(r)
    return y

def sbc(reps=80,seed=4218):
    rng=np.random.default_rng(seed); grid=axes('sbc'); h=np.arange(100,dtype=float); rows=[]
    for j in range(reps):
        w=20+5*np.sin(h/8)+rng.normal(0,.5,len(h)); oil=20+3*np.cos(h/17)+rng.normal(0,.3,len(h));a=pd.DataFrame(dict(hv_mid_c=w,lv_mid_c=w,top_oil_c=oil,bottom_oil_c=oil),index=pd.date_range('2000-01-01',periods=len(h),freq='h'))
        tau=rng.choice(grid[0]);decay=rng.choice(grid[1],p=np.r_[np.full(len(grid[1])-1,(6/7)/(len(grid[1])-1)),1/7]);ratio=rng.choice(grid[2]);r=1/rng.gamma(2,10);beta=np.array([270.,3.,1.])+np.array([100.,10.,10.])*rng.normal(size=3)*np.sqrt(r);truth=np.r_[tau,decay,ratio,beta,r]
        y=prior_sim(h,design(a,'lag_two_oil',tau),decay,ratio,beta,r,rng);y[20:32]=np.nan;y[rng.choice(len(y),10,replace=False)]=np.nan;a['clamp_kn']=y
        post=posterior(a,np.ones(len(h),bool),axes=grid,rw_mass=1/7);s=draws(post,rng,400)
        for k,name in enumerate(NAMES):
            less=(s[:,k]<truth[k]).sum();equal=(s[:,k]==truth[k]).sum();rank=(less+rng.integers(equal+1)+rng.random())/(len(s)+1);lo,hi=np.quantile(s[:,k],[.05,.95],method='inverted_cdf');rows.append(dict(replicate=j,parameter=name,rank=rank,covered90=bool(lo<=truth[k]<=hi),truth=truth[k]))
    return pd.DataFrame(rows)

def main():
    out=Path('results/v042');out.mkdir(exist_ok=True,parents=True);a,_,_=load('data/raw');train=a.index<pd.Timestamp('2024-07-01');test=a.index>=pd.Timestamp('2024-10-01');h=hours(a.index);cut=h[np.flatnonzero(test)[0]];y=a.clamp_kn.to_numpy();rng=np.random.default_rng(4219);summ=[];metrics=[];boundary=[]
    for level,prior in [('coarse',1.),('fine',1.),('fine',.1)]:
        p=posterior(a,train,prior,axes(level),1/7);s=draws(p,rng,600);g,prob,*_=p;np.save(out/f'posterior_{level}_{prior}.npy',s);pd.DataFrame(np.c_[g[:,:3],prob],columns=NAMES[:3]+['probability']).to_csv(out/f'grid_{level}_{prior}.csv',index=False)
        for k,name in enumerate(NAMES):
            lo,mid,hi=np.quantile(s[:,k],[.05,.5,.95],method='inverted_cdf');summ.append(dict(level=level,prior=prior,parameter=name,p05=lo,median=mid,p95=hi))
        for k,name in enumerate(NAMES[:3]):
            axis=axes(level)[k];finite=axis[np.isfinite(axis)];boundary.append(dict(level=level,prior=prior,parameter=name,lower_mass=prob[g[:,k]==finite.min()].sum(),upper_finite_mass=prob[g[:,k]==finite.max()].sum(),rw_mass=prob[np.isinf(g[:,k])].sum()))
        for cadence in [1,24,168,0]:
            observe=(~test)|((np.mod(h-cut,cadence)==0)&test) if cadence else ~test
            mu,var=predict(a,s,observe);mid=np.mean(mu,axis=1);sim=mu+rng.normal(size=mu.shape)*np.sqrt(var);lo,hi=np.quantile(sim,[.05,.95],axis=1);metrics.append(dict(level=level,prior=prior,cadence_h=cadence,**interval_metrics(y[test],mid[test],lo[test],hi[test])))
        print(level,prior,'grid',len(g),flush=True)
    pd.DataFrame(summ).to_csv(out/'bayes_refinement_summary.csv',index=False);pd.DataFrame(boundary).to_csv(out/'bayes_boundary_mass.csv',index=False);pd.DataFrame(metrics).to_csv(out/'bayes_refinement_metrics.csv',index=False)
    d=sbc();d.to_csv(out/'sbc_ranks.csv',index=False);rows=[]
    for name,x in d.groupby('parameter'):
        stat,p=kstest(x['rank'],'uniform');rows.append(dict(parameter=name,replicates=len(x),ks_statistic=stat,ks_pvalue=p,empirical_90_coverage=x.covered90.mean(),rank_mean=x['rank'].mean()))
    pd.DataFrame(rows).to_csv(out/'sbc_summary.csv',index=False);print(pd.DataFrame(rows).to_string(index=False),flush=True)
if __name__=='__main__':main()
