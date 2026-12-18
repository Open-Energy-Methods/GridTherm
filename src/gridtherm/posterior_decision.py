"""One-off prospective reading value under a frozen mechanical posterior.
Conditional replay with measured future ambient/current drivers, not an operational forecast.
No extra reading is retained across origins: this is not a sequential sensor-control trial.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr, logsumexp, xlogy
from .data import load
from .reduction import design
from .bayes_force import predict
from .rolling import inputs,fit_model,origins,trajectory
from .cascade_uncertainty import propagate_force
from .decision_value import THRESHOLDS,RATIOS,COSTS,action

def probabilities(z,mu0,v0,mu1,v1,cov,threshold):
    """Posterior predictive event probabilities after candidate measurement z.
    Equally weighted bivariate-normal components; posterior weights updated for this one observation.
    """
    z=np.atleast_1d(z);delta=z[:,None]-mu0;lw=-.5*(delta**2/v0+np.log(v0));w=np.exp(lw-logsumexp(lw,axis=1,keepdims=True));m=mu1+delta*cov/v0;v=np.maximum(v1-cov**2/v0,1e-12)
    return np.sum(w*ndtr((threshold-m)/np.sqrt(v)),axis=1)

def value(p,pp,r):
    """Control-variate EVSI: expected benefit relative to the prior optimal action."""
    pp=np.asarray(pp);prior_action=action(p,r);risk=min(r*p,1-p);after=np.minimum(r*pp,1-pp);fixed=np.where(prior_action,1-pp,r*pp);benefit=fixed-after
    return risk,float(benefit.mean()),float(benefit.std(ddof=1)/np.sqrt(len(pp)))

def bernoulli_info(p,pp):
    p=np.clip(p,1e-12,1-1e-12);pp=np.asarray(pp)
    return float(np.mean(xlogy(pp,pp/p)+xlogy(1-pp,(1-pp)/(1-p))))

def main():
    out=Path('results/v050');a,_,_=load('data/raw');y,amb,q,h=inputs(a);force=a.clamp_kn.to_numpy();rng=np.random.default_rng(5051);H=24
    train=a.index<pd.Timestamp('2024-07-01');mask=a.index>=pd.Timestamp('2024-10-01');model=fit_model(a,train)
    s=np.load('results/v041/force_posterior_1.0.npy');s=s[rng.choice(len(s),400,replace=False)];tau,decay,ratio=s[:,:3].T;phi=np.exp(-1/decay);rw=phi==1;r=s[:,6];den=np.where(rw,1,1-phi**2);f=phi**H;Q=ratio*r*np.where(rw,H,(1-f*f)/den)
    base=np.empty((len(a),len(s)));z=np.empty_like(base)
    for t in np.unique(tau):
        sel=tau==t;X=design(a,'lag_two_oil',t);base[:,sel]=X@s[sel,3:6].T;z[:,sel]=-X[:,2,None]
    # Full past archive through September, weekly scheduled updates thereafter.
    start=h[np.flatnonzero(mask)[0]];observe=(~mask)|(np.mod(h-start,168)==0);mu,var=predict(a,s,observe);rows=[]
    for k in origins(h,mask,H):
        if observe[k] or not np.isfinite(force[k]+force[k+H]):continue
        P=np.maximum(var[k]-r,0);d=mu[k]-base[k];mu0=mu[k];v0=var[k];v1=f*f*P+Q+r;cov=f*P
        paths=trajectory(model,y,amb,q,k,H,'AR',rng,len(s));mu1=propagate_force(s,z[k],paths,f*d)
        n_mc=1024;ii=rng.integers(len(s),size=n_mc);candidate=mu0[ii]+np.sqrt(v0[ii])*rng.normal(size=n_mc)
        for threshold in THRESHOLDS:
            p=float(ndtr((threshold-mu1)/np.sqrt(v1)).mean());pp=probabilities(candidate,mu0,v0,mu1,v1,cov,threshold);pobs=float(probabilities([force[k]],mu0,v0,mu1,v1,cov,threshold)[0]);event=bool(force[k+H]<threshold)
            for rr in RATIOS:
                risk,evsi,se=value(p,pp,rr);ap=bool(action(p,rr));ao=bool(action(pobs,rr));l0=float((ap and not event)+rr*(not ap and event));l1=float((ao and not event)+rr*(not ao and event))
                rows.append(dict(origin=str(a.index[k]),horizon_h=H,threshold=threshold,miss_ratio=rr,prior_probability=p,posterior_probability=pobs,event=event,prior_risk=risk,model_evsi=evsi,evsi_mc_se=se,event_information_nats=bernoulli_info(p,pp),prior_alert=ap,posterior_alert=ao,loss_without=l0,loss_with=l1))
    d=pd.DataFrame(rows);d.to_csv(out/'posterior_evsi_cases.csv',index=False);results=[]
    for (t,r),g in d.groupby(['threshold','miss_ratio']):
        for c in COSTS:
            for method in ['never','always','evsi']:
                take=np.zeros(len(g),bool) if method=='never' else np.ones(len(g),bool) if method=='always' else g.model_evsi.to_numpy()>c
                p=np.where(take,g.posterior_probability,g.prior_probability);cost=np.where(take,g.loss_with+c,g.loss_without)
                results.append(dict(threshold=t,miss_ratio=r,cost=c,method=method,n=len(g),event_rate=g.event.mean(),readings=int(take.sum()),mean_total_loss=cost.mean(),brier=np.mean((p-g.event)**2),mean_model_evsi=g.model_evsi.mean(),mean_realised_gain=(g.loss_without-g.loss_with).mean(),mean_event_information_nats=g.event_information_nats.mean(),decision_changes=int((g.prior_alert!=g.posterior_alert).sum())))
    v=pd.DataFrame(results);v.to_csv(out/'posterior_evsi_policy.csv',index=False);print(v.query('threshold==260 and miss_ratio==5 and cost in [0.0,0.1,0.25]').to_string(index=False));print('origins',d.origin.nunique())
if __name__=='__main__':main()
