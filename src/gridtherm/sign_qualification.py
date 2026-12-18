"""Compare unconstrained and positive structural-gain prior, accounting for truncation.
No physical sign is imposed on the unrestricted comparator; sign-constrained inference is a separate model.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from scipy.special import logsumexp
from .bayes_force import posterior,draws,predict
from .bayes_calibration import NAMES
from .data import load
from .uncertainty import hours,interval_metrics

def positive_weights(post):
    g,p,m,V,b,an=post;scale=np.sqrt(b/an*V[:,2,2]);lp=t.logsf(-m[:,2]/scale,2*an);logw=np.full(len(p),-np.inf);np.log(p,out=logw,where=p>0);logw+=lp;return np.exp(logw-logsumexp(logw)),lp

def positive_draws(post,rng,n=600):
    g,p,m,V,b,an=post;w,lp=positive_weights(post);idx=rng.choice(len(g),n,p=w);mu=m[idx];C=V[idx];B=b[idx];scale=np.sqrt(B/an*C[:,2,2]);bs=mu[:,2]+scale*t.isf(np.exp(lp[idx])*rng.uniform(np.finfo(float).eps,1,n),2*an);delta=bs-mu[:,2];cross=C[:,:2,2];v=C[:,2,2];mean=mu[:,:2]+cross/v[:,None]*delta[:,None];cov=C[:,:2,:2]-np.einsum('ni,nj->nij',cross,cross)/v[:,None,None];r=1/rng.gamma(an+.5,1/(B+.5*delta**2/v));beta=mean+np.einsum('nij,nj->ni',np.linalg.cholesky(cov),rng.normal(size=(n,2)))*np.sqrt(r[:,None]);return np.c_[g[idx,:3],beta,bs,r]

def main():
    a,_,_=load('data/raw');train=a.index<pd.Timestamp('2024-07-01');test=a.index>=pd.Timestamp('2024-10-01');h=hours(a.index);cut=h[np.flatnonzero(test)[0]];y=a.clamp_kn.to_numpy();rng=np.random.default_rng(4223);out=Path('results/v042');axes=(np.r_[.025,.05,.1,.2,.35,.5,np.geomspace(1,768,13)],np.r_[np.geomspace(6,17280,13),np.inf],np.geomspace(.001,1e5,21));post=posterior(a,train,axes=axes,rw_mass=1/7);g,p,*_=post;w,lp=positive_weights(post);pd.DataFrame(np.c_[g[:,:3],p,w],columns=NAMES[:3]+['unrestricted_probability','positive_probability']).to_csv(out/'sign_grid.csv',index=False);summary=[];results=[]
    for name,s,prob in [('unrestricted',draws(post,rng,600),p),('positive_structure',positive_draws(post,rng,600),w)]:
        np.save(out/f'sign_{name}_posterior.npy',s)
        for k,param in enumerate(NAMES):
            lo,mid,hi=np.quantile(s[:,k],[.05,.5,.95],method='inverted_cdf');summary.append(dict(model=name,parameter=param,p05=lo,median=mid,p95=hi,nonpositive_fraction=(s[:,k]<=0).mean()))
        for cadence in [1,24,168,0]:
            obs=(~test)|((np.mod(h-cut,cadence)==0)&test) if cadence else ~test;mu,var=predict(a,s,obs);m=mu.mean(1);sim=mu+rng.normal(size=mu.shape)*np.sqrt(var);lo,hi=np.quantile(sim,[.05,.95],axis=1);results.append(dict(model=name,cadence=cadence,**interval_metrics(y[test],m[test],lo[test],hi[test])))
    pd.DataFrame(summary).to_csv(out/'sign_summary.csv',index=False);pd.DataFrame(results).to_csv(out/'sign_metrics.csv',index=False);print(pd.DataFrame(summary).to_string(index=False));print(pd.DataFrame(results).to_string(index=False));print('posterior probability structural gain positive',np.sum(p*np.exp(lp)))
if __name__=='__main__':main()
