"""Finite-grid marginal Bayesian Gaussian mechanical discrepancy model."""
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from pathlib import Path
from numba import njit
from .data import load
from .reduction import design
from .uncertainty import hours, interval_metrics

@njit
def whiten(z,h,phi,ratio,observed):
    P=100. if phi==1. else ratio/(1-phi*phi)
    m=np.zeros(z.shape[1]);out=np.zeros_like(z);ld=0.
    for i in range(len(h)):
        if i:
            dt=h[i]-h[i-1];f=phi**dt
            P=f*f*P+ratio*(dt if phi==1. else (1-f*f)/(1-phi*phi));m=f*m
        if observed[i]:
            v=P+1.;innov=z[i]-m;out[i]=innov/np.sqrt(v);ld+=np.log(v);m+=P/v*innov;P=P/v
    return out,ld

def posterior(a,train,prior_multiplier=1.,axes=None,rw_mass=None):
    ix=np.flatnonzero(train);h=hours(a.index)[ix];y=a.clamp_kn.to_numpy()[ix];ok=np.isfinite(y);n=ok.sum()
    m0=np.array([270.,3.,1.]);V0=np.diag([10000.,100.,100.])*prior_multiplier;P0=np.linalg.inv(V0);an=2+n/2;rows=[];means=[];cov=[];scales=[]
    taus,decays,ratios=axes if axes is not None else ([24.,48.,96.,192.,384.],[24.,72.,168.,504.,1512.,4320.,np.inf],np.geomspace(.01,10000,13))
    for tau in taus:
        X=design(a,'lag_two_oil',tau)[ix];z=np.c_[np.nan_to_num(y),X]
        for decay in decays:
            phi=np.exp(-1/decay)
            for ratio in ratios:
                w,ld=whiten(z,h,phi,ratio,ok);Y=w[ok,0];D=w[ok,1:];P=P0+D.T@D;V=np.linalg.inv(P);m=V@(P0@m0+D.T@Y);bn=.1+.5*(np.sum((Y-D@m)**2)+(m-m0)@P0@(m-m0));lp=-.5*(ld+np.linalg.slogdet(P)[1]+np.linalg.slogdet(V0)[1])-an*np.log(bn)
                lp+=0 if rw_mass is None else np.log(rw_mass if np.isinf(decay) else (1-rw_mass)/(len(decays)-1))
                rows.append([tau,decay,ratio,lp]);means.append(m);cov.append(V);scales.append(bn)
    g=np.array(rows);p=np.exp(g[:,3]-logsumexp(g[:,3]));return g,p,np.array(means),np.array(cov),np.array(scales),an

def draws(post,rng,n=600):
    g,p,m,V,b,an=post;i=rng.choice(len(g),n,p=p);s2=1/rng.gamma(an,1/b[i]);beta=m[i]+np.einsum('nij,nj->ni',np.linalg.cholesky(V[i]),rng.normal(size=(n,3)))*np.sqrt(s2[:,None]);return np.c_[g[i,:3],beta,s2]

def predict(a,samples,observe):
    h=hours(a.index);y=a.clamp_kn.to_numpy();tau,decay,ratio=samples[:,:3].T;beta=samples[:,3:6];r=samples[:,6];phi=np.exp(-1/decay);rw=phi==1.;den=np.where(rw,1,1-phi**2);P=np.where(rw,100,ratio/den)*r;m=np.zeros(len(samples));base=np.empty((len(a),len(samples)))
    for t in np.unique(tau):
        sel=tau==t;base[:,sel]=design(a,'lag_two_oil',t)@beta[sel].T
    mu=np.empty_like(base);var=np.empty_like(base)
    for i in range(len(h)):
        if i:
            dt=h[i]-h[i-1];f=phi**dt;P=f*f*P+ratio*r*np.where(rw,dt,(1-f*f)/den);m=f*m
        mu[i]=base[i]+m;var[i]=P+r
        if observe[i] and np.isfinite(y[i]):m+=P/(P+r)*(y[i]-mu[i]);P=P*r/(P+r)
    return mu,var

def main():
    out=Path('results/v041');a,_,_=load('data/raw');y=a.clamp_kn.to_numpy();h=hours(a.index);train=a.index<pd.Timestamp('2024-07-01');test=a.index>=pd.Timestamp('2024-10-01');rng=np.random.default_rng(4118);cut=h[np.flatnonzero(test)[0]];summary=[];results=[]
    for prior in [1.,.1]:
        post=posterior(a,train,prior);s=draws(post,rng);np.save(out/f'force_posterior_{prior}.npy',s);g,p,*_=post;pd.DataFrame(np.c_[g[:,:3],p],columns=['tau_h','decay_h','q_over_r','probability']).to_csv(out/f'force_grid_{prior}.csv',index=False)
        for j,k in enumerate(['tau_h','decay_h','q_over_r','offset','winding_gain','structure_gain','measurement_variance']):
            v=s[:,j];q=np.quantile(v,[.05,.5,.95],method='inverted_cdf');summary.append(dict(prior=prior,parameter=k,p05=q[0],median=q[1],p95=q[2],nonpositive_fraction=np.mean(v<=0)))
        for cadence in [1,24,168,0]:
            observe=(~test)|((np.mod(h-cut,cadence)==0)&test) if cadence else ~test
            mu,var=predict(a,s,observe);mid=np.mean(mu,axis=1);sim=mu+rng.normal(size=mu.shape)*np.sqrt(var);lo,hi=np.quantile(sim,[.05,.95],axis=1);results.append(dict(prior=prior,cadence_h=cadence,**interval_metrics(y[test],mid[test],lo[test],hi[test])))
    pd.DataFrame(summary).to_csv(out/'bayes_force_summary.csv',index=False);pd.DataFrame(results).to_csv(out/'bayes_force_metrics.csv',index=False);print(pd.DataFrame(results).to_string(index=False));print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__':main()
