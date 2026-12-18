"""Conditional thermal innovation + mechanical posterior cascade.
No unknown-future-driver forecasts, no joint physical posterior. Same paired latent noise across scenarios.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from .data import load
from .reduction import design
from .bayes_force import predict
from .uncertainty import interval_metrics
from .rolling import inputs,fit_model,origins,trajectory

def propagate_force(s, z0, paths, latent):
    """paths[time,draw,target] in [top,bottom,HV,LV]. z0 measured history through origin."""
    tau=s[:,0];rho=np.exp(-1/tau);z=z0.copy()
    for t in range(len(paths)-1):z=rho*z+(1-rho)*(paths[t,:,:2].mean(1)-20)
    w=paths[-1,:,2:].mean(1)-20
    return s[:,3]+s[:,4]*w-s[:,5]*z+latent

def main():
    a,_,_=load('data/raw');out=Path('results/v042');y,amb,q,h=inputs(a);force=a.clamp_kn.to_numpy();model=fit_model(a,a.index<pd.Timestamp('2024-07-01'));mask=a.index>=pd.Timestamp('2024-10-01');rng=np.random.default_rng(4221);rows=[]
    for name,file in [('v041_reference','results/v041/force_posterior_1.0.npy'),('refined_unconstrained','results/v042/posterior_fine_1.0.npy')]:
        samples=np.load(file);s=samples[rng.choice(len(samples),400,replace=False)];n=len(s);tau,decay,ratio=s[:,:3].T;phi=np.exp(-1/decay);rw=phi==1;r=s[:,6];den=np.where(rw,1,1-phi**2);base=np.empty((len(a),n));z=np.empty_like(base)
        for t in np.unique(tau):
            sel=tau==t;X=design(a,'lag_two_oil',t);base[:,sel]=X@s[sel,3:6].T;z[:,sel]=-X[:,2,None]
        mu,var=predict(a,s,np.isfinite(force));
        for H in [6,24,72,168]:
            for k in origins(h,mask,H):
                if not np.isfinite(force[k]+force[k+H]):continue
                P=var[k]-r;d=mu[k]-base[k];d=d+P/(P+r)*(force[k]-mu[k]);P=P*r/(P+r);f=phi**H;v=f*f*P+ratio*r*np.where(rw,H,(1-f*f)/den)+r;latent=f*d+rng.normal(size=n)*np.sqrt(v)
                truth=np.broadcast_to(y[k:k+H+1,None,:],(H+1,n,4));thermal=trajectory(model,y,amb,q,k,H,'AR',rng,n);thermal_iid=trajectory(model,y,amb,q,k,H,'IID',rng,n)
                for kind,path in [('observed_temperature_oracle',truth),('simulated_joint_AR',thermal),('simulated_independent_IID',thermal_iid)]:
                    pred=propagate_force(s,z[k],path,latent);lo,mid,hi=np.quantile(pred,[.05,.5,.95]);rows.append(dict(model=name,method=kind,horizon=H,origin=str(a.index[k]),observed=force[k+H],mean=mid,lo90=lo,hi90=hi))
    d=pd.DataFrame(rows);d.to_csv(out/'cascade_predictions.csv',index=False);results=[]
    for key,g in d.groupby(['model','method','horizon']):results.append(dict(zip(['model','method','horizon'],key),**interval_metrics(g.observed.to_numpy(),g['mean'].to_numpy(),g.lo90.to_numpy(),g.hi90.to_numpy())))
    pd.DataFrame(results).to_csv(out/'cascade_metrics.csv',index=False);print(pd.DataFrame(results).to_string(index=False))
if __name__=='__main__':main()
