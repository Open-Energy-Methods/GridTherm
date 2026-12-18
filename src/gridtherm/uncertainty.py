"""Conditional Bayesian thermal regression and causal Gaussian force state estimation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.optimize import minimize
from .data import load, metrics
from .reduction import design, fit_force
from .annual import TARGETS, partitions

def hours(index):
    return (index.asi8-index.asi8[0])/3.6e12

def state_filter(y,h,observe,phi,q,r):
    """Return pre-assimilation observation mean/variance; missing observations ignored."""
    if not (0<phi<=1 and q>0 and r>0) or np.any(np.diff(h)<=0):raise ValueError('invalid state model')
    m=0.; P=q/(1-phi**2) if phi<1 else 100.
    mean=np.empty(len(y)); var=np.empty(len(y))
    for i in range(len(y)):
        if i:
            dt=h[i]-h[i-1]; f=phi**dt
            P=f*f*P+q*(dt if phi==1 else -np.expm1(2*dt*np.log(phi))/(1-phi**2));m=f*m
        mean[i]=m;var[i]=P+r
        if observe[i] and np.isfinite(y[i]):
            m+=P/(P+r)*(y[i]-m);P=P*r/(P+r)
    return mean,var

def nll(y,m,v):
    ok=np.isfinite(y);return float(np.mean(.5*(np.log(2*np.pi*v[ok])+(y[ok]-m[ok])**2/v[ok])))

def fit_state(y,h,kind):
    def unpack(z):return (1.,*np.exp(z)) if kind=='rw' else (np.exp(-1/np.exp(z[0])),*np.exp(z[1:]))
    def obj(z):return nll(y,*state_filter(y,h,np.isfinite(y),*unpack(z)))
    bounds=[(-14,5),(-12,5)] if kind=='rw' else [(0,np.log(8760)),(-14,5),(-12,5)]
    starts=[[-4,-2],[-7,0]] if kind=='rw' else [[np.log(72),-4,-2],[np.log(720),-7,0]]
    fits=[minimize(obj,s,bounds=bounds,method='L-BFGS-B') for s in starts];f=min(fits,key=lambda a:a.fun)
    return unpack(f.x),dict(success=bool(f.success),objective=float(f.fun),starts=[float(v.fun) for v in fits])

def schedule(h,cut,period):return (h<cut) if period==0 else (h<cut)|((h>=cut)&(np.mod(h-cut,period)==0))

def interval_metrics(y,m,lo,hi):
    ok=np.isfinite(y)&np.isfinite(m)&np.isfinite(lo)&np.isfinite(hi);y,m,lo,hi=[a[ok] for a in (y,m,lo,hi)]
    return dict(**metrics(m,y),coverage90=float(np.mean((y>=lo)&(y<=hi))),width90=float(np.mean(hi-lo)),interval_score90=float(np.mean(hi-lo+20*np.maximum(lo-y,0)+20*np.maximum(y-hi,0))))

def block_bootstrap(X,y,h,train,block,rng,n=300):
    valid=train&np.isfinite(y)&np.isfinite(X).all(1)
    starts=np.array([i for i in range(len(y)-block+1) if valid[i:i+block].all() and h[i+block-1]-h[i]==block-1]);samples=[]
    for _ in range(n):
        idx=(rng.choice(starts,int(np.ceil(valid.sum()/block)))[:,None]+np.arange(block)).ravel()[:valid.sum()]
        samples.append(fit_force(X[idx],y[idx],np.ones(len(idx),bool),'lag_two_oil'))
    return np.array(samples),len(starts)

def thermal_posterior(y,a,i,h,train,grid=None,prior_scale=.1):
    """Proper NIG prior: beta|s2 ~ N([10,5],s2*10000 I), s2 ~ IG(2,.1).
    Discrete log-uniform tau prior. Likelihood conditional on previous measured temperature.
    """
    grid=np.geomspace(.5,168,240) if grid is None else np.asarray(grid)
    good=train[1:]&train[:-1]&(np.diff(h)==1)&np.isfinite(y[1:])&np.isfinite(y[:-1]);n=int(good.sum())
    yy=y[1:][good];prev=y[:-1][good];aa=a[:-1][good];xx=np.c_[np.ones(n),(i[:-1][good]/40)**2]
    m0=np.array([10.,5.]);P0=np.eye(2)/10000;an=2+n/2;means=[];cov=[];scales=[];logs=[]
    for tau in grid:
        rho=np.exp(-1/tau);X=(1-rho)*xx;z=yy-rho*prev-(1-rho)*aa;P=P0+X.T@X;V=np.linalg.inv(P);m=V@(P0@m0+X.T@z)
        bn=prior_scale+.5*(np.sum((z-X@m)**2)+(m-m0)@P0@(m-m0));logs.append(-.5*np.linalg.slogdet(P)[1]-an*np.log(bn));means.append(m);cov.append(V);scales.append(bn)
    return grid,np.exp(logs-logsumexp(logs)),np.array(means),np.array(cov),np.array(scales),an,n

def draw_thermal(posterior,rng,n=800):
    grid,p,m,V,b,an,_=posterior;ind=rng.choice(len(grid),n,p=p);s2=1/rng.gamma(an,1/b[ind]);beta=m[ind]+np.einsum('nij,nj->ni',np.linalg.cholesky(V[ind]),rng.normal(size=(n,2)))*np.sqrt(s2[:,None]);return np.c_[grid[ind],beta,np.sqrt(s2)]

def thermal_draw_predictions(draws,index,ambient,current,y,rng):
    tau,off,gain,sd=draws.T;rho=np.exp(-1/tau);n=len(draws);out=np.empty((len(y),n));valid=np.ones(len(y),bool)
    for s,e in partitions(index):
        out[s]=y[s];valid[s]=False
        for k in range(s+1,e):out[k]=rho*out[k-1]+(1-rho)*(ambient[k-1]+off+gain*(current[k-1]/40)**2)+rng.normal(size=n)*sd
    return out,valid

def main():
    out=Path('results/v040');out.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(20261217)
    a,c,_=load('data/raw');ix=a.index;h=hours(ix);train=ix<pd.Timestamp('2024-07-01');val=(ix>=pd.Timestamp('2024-07-01'))&(ix<pd.Timestamp('2024-10-01'));test=ix>=pd.Timestamp('2024-10-01');vcut=h[np.flatnonzero(val)[0]];tcut=h[np.flatnonzero(test)[0]]
    diag=json.loads(Path('results/v030/diagnostics.json').read_text())['force'];name=diag['selected'];tau=diag['parameters'][name]['tau_h'];X=design(a,'lag_two_oil',tau);coef=np.asarray(diag['parameters'][name]['coefficients']);base=X@coef;y=a.clamp_kn.to_numpy();res=y-base
    ac=[]
    for split,s in [('train',train),('validation',val),('development_Q4',test)]:
        x=np.where(s,res,np.nan);series=pd.Series(x,index=h)
        for lag in [1,6,24,48,168,336]:
            z=series.reindex(h+lag).to_numpy();m=np.isfinite(x)&np.isfinite(z);ac.append(dict(split=split,lag_h=lag,pairs=int(m.sum()),correlation=float(np.corrcoef(x[m],z[m])[0,1])))
    pd.DataFrame(ac).to_csv(out/'residual_acf.csv',index=False)
    fits={};valrows=[]
    for kind in ['ou','rw']:
        p,d=fit_state(res[train],h[train],kind);fits[kind]=dict(phi=p[0],q=p[1],r=p[2],**d);mu,var=state_filter(res,h,schedule(h,vcut,24)&~test,*p);valrows.append(dict(model=kind,nll24=nll(res[val],mu[val],var[val]),**interval_metrics(y[val],(base+mu)[val],(base+mu-1.6448536*np.sqrt(var))[val],(base+mu+1.6448536*np.sqrt(var))[val])))
    selected=min(valrows,key=lambda x:x['nll24'])['model'];p=tuple(fits[selected][k] for k in ['phi','q','r']);pd.DataFrame(valrows).to_csv(out/'state_selection.csv',index=False)
    rows=[];pred=pd.DataFrame({'observed_kn':y,'baseline_kn':base},index=ix);sigma=np.nanstd(res[train],ddof=3)
    for period in [1,24,168,0]:
        observed=schedule(h,tcut,period);mu,var=state_filter(res,h,observed,*p);rw_mu,rw_var=state_filter(res,h,observed,*[fits['rw'][k] for k in ['phi','q','r']]);last=pd.Series(np.where(observed,res,np.nan)).ffill().shift().fillna(0).to_numpy()
        for model,m,sd in [('fixed_baseline',base,np.full(len(y),sigma)),('last_residual',base+last,None),(selected,base+mu,np.sqrt(var)),('rw_reference',base+rw_mu,np.sqrt(rw_var))]:
            row=metrics(m[test],y[test]) if sd is None else interval_metrics(y[test],m[test],(m-1.6448536*sd)[test],(m+1.6448536*sd)[test]);rows.append(dict(period_h=period,model=model,updates=int((test&observed&np.isfinite(y)).sum()),**row))
        pred[f'{period}h_mean']=base+mu;pred[f'{period}h_lo']=base+mu-1.6448536*np.sqrt(var);pred[f'{period}h_hi']=base+mu+1.6448536*np.sqrt(var);pred[f'{period}h_update']=observed&np.isfinite(y)
        mask=test&~observed&np.isfinite(y)
        if mask.any():rows.append(dict(period_h=period,model=selected+'_withheld_only',updates=int((test&observed&np.isfinite(y)).sum()),**interval_metrics(y[mask],(base+mu)[mask],(base+mu-1.6448536*np.sqrt(var))[mask],(base+mu+1.6448536*np.sqrt(var))[mask])))
    pd.DataFrame(rows).to_csv(out/'state_metrics.csv',index=False);pred.to_csv(out/'state_predictions.csv')
    bs=[]
    for block in [24,168]:
        samples,n=block_bootstrap(X,y,h,train,block,rng);np.save(out/f'bootstrap_{block}h.npy',samples)
        for j,k in enumerate(['offset_kn','winding_kn_per_k','structure_kn_per_k']):
            lo,med,hi=np.quantile(samples[:,j],[.05,.5,.95]);bs.append(dict(block_h=block,eligible_starts=n,replicates=len(samples),parameter=k,p05=lo,median=med,p95=hi))
    pd.DataFrame(bs).to_csv(out/'bootstrap_summary.csv',index=False)
    tr=[];tsummary=[];tp=pd.DataFrame(index=ix);amb=a.ambient_c.to_numpy();cur=a.current_a.to_numpy()
    for target in TARGETS:
        obs=a[target].to_numpy();post=thermal_posterior(obs,amb,cur,h,train);draw=draw_thermal(post,rng);np.save(out/f'posterior_{target}.npy',draw)
        for j,k in enumerate(['tau_h','offset_K','gain_K','innovation_sd_K']):
            lo,med,hi=np.quantile(draw[:,j],[.05,.5,.95]);tsummary.append(dict(target=target,parameter=k,p05=lo,median=med,p95=hi,training_transitions=post[-1],nonpositive_fraction=float(np.mean(draw[:,j]<=0))))
        trajectories,valid=thermal_draw_predictions(draw,ix,amb,cur,obs,rng);lo,mid,hi=np.quantile(trajectories,[.05,.5,.95],axis=1);tp[target+'_lo']=lo;tp[target+'_median']=mid;tp[target+'_hi']=hi;tp[target+'_observed']=obs
        # Empirical validation-only scale, no formal conformal guarantee for correlated data.
        denom=np.where(obs>=mid,hi-mid,mid-lo); mask=val&valid&(denom>0); scale=float(np.quantile(np.abs(obs[mask]-mid[mask])/denom[mask],.9,method='higher')); clo=mid-scale*(mid-lo); chi=mid+scale*(hi-mid)
        tp[target+'_calibrated_lo']=clo;tp[target+'_calibrated_hi']=chi
        for split,s in [('validation',val),('development_Q4',test)]:
            m=s&valid
            for method,l,u in [('raw',lo,hi),('validation_scaled',clo,chi)]:tr.append(dict(target=target,split=split,method=method,validation_scale=scale,**interval_metrics(obs[m],mid[m],l[m],u[m])))
    pd.DataFrame(tr).to_csv(out/'thermal_intervals.csv',index=False);pd.DataFrame(tsummary).to_csv(out/'thermal_posterior_summary.csv',index=False);tp.to_csv(out/'thermal_predictions.csv')
    (out/'diagnostics.json').write_text(json.dumps(dict(seed=20261217,selected_state=selected,state_fits=fits,baseline=name,baseline_coefficients=coef.tolist(),thermal_draws=800,bootstrap_replicates_per_block=300,selection='validation NLL at 24h cadence; Q4 reused development period',force_parameters='plug-in maximum likelihood; exact Gaussian conditional state inference; not full Bayesian parameter inference'),indent=2))
    print(pd.DataFrame(valrows).to_string(index=False));print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(tr).to_string(index=False));print(pd.DataFrame(bs).to_string(index=False));print(fits)

if __name__=='__main__':main()
