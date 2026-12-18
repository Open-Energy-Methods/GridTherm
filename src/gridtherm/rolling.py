"""Rolling-origin, conditional thermal replay; multivariate autoregressive innovations.
Future current and ambient are observed drivers; temperature observations after origin are never used as inputs.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from .annual import TARGETS
from .data import load
from .uncertainty import interval_metrics
Z90=1.6448536269514722
HORIZONS=(6,24,72,168)

def inputs(a):return a[TARGETS].to_numpy(),a.ambient_c.to_numpy(),(a.current_a.to_numpy()/40)**2,a.index.asi8//3600000000000

def fit_model(a,train):
    y,amb,q,h=inputs(a);ok=train[1:]&train[:-1]&(np.diff(h)==1);ps=[];e=np.full_like(y,np.nan)
    for j in range(4):
        def residual(p):
            rho=np.exp(-1/p[0]);return (y[1:,j]-rho*y[:-1,j]-(1-rho)*(amb[:-1]+p[1]+p[2]*q[:-1]))[ok]
        r=least_squares(residual,[12,5,3],bounds=([.1,0,0],[720,80,200]));p=r.x;ps.append(p);rho=np.exp(-1/p[0]);e[1:,j]=np.where(np.diff(h)==1,y[1:,j]-rho*y[:-1,j]-(1-rho)*(amb[:-1]+p[1]+p[2]*q[:-1]),np.nan)
    ee=e[1:];m=ee[ok].mean(0);C=np.cov(ee[ok].T);ok2=ok[1:]&ok[:-1];prev=e[1:-1][ok2]-m;cur=e[2:][ok2]-m;phi=np.clip((prev*cur).sum(0)/(prev**2).sum(0),-.98,.98);C_ar=np.cov((cur-phi*prev).T)
    return np.array(ps),m,C,phi,C_ar,e

def origins(h,mask,H):
    # Within each evaluation block, disjoint target horizons; all inputs contiguous.
    candidates=np.flatnonzero(mask);out=[];last=-1
    for k in candidates:
        if k<1 or k+H>=len(h) or k<last or not mask[k+H] or h[k]-h[k-1]!=1 or h[k+H]-h[k]!=H:continue
        out.append(k);last=k+H
    return out

def trajectory(model,y,amb,q,k,H,kind='AR',rng=None,n=1):
    p,m,C,phi,C_ar,e=model;rho=np.exp(-1/p[:,0]);offset=p[:,1];gain=p[:,2];ar=phi if kind=='AR' else np.zeros(4);Q=C_ar if kind=='AR' else np.diag(np.diag(C));state=np.r_[y[k],e[k]-m];A=np.block([[np.diag(rho),np.diag(ar)],[np.zeros((4,4)),np.diag(ar)]]);G=np.r_[np.eye(4),np.eye(4)];P=np.zeros((8,8));paths=[]
    if rng is not None:T=np.tile(y[k],(n,1));r=np.tile(e[k]-m,(n,1));paths=[T.copy()]
    for t in range(k,k+H):
        v=(1-rho)*(amb[t]+offset+gain*q[t])+m;state=A@state+np.r_[v,np.zeros(4)];P=A@P@A.T+G@Q@G.T
        if rng is not None:
            r=ar*r+rng.multivariate_normal(np.zeros(4),Q,size=n);T=rho*T+v+r;paths.append(T.copy())
    return (state[:4],P[:4,:4]) if rng is None else np.array(paths)

def evaluate(a,model,mask,period,split):
    y,amb,q,h=inputs(a);rows=[]
    for H in HORIZONS:
        for k in origins(h,mask,H):
            for kind in ['IID','AR']:
                mu,V=trajectory(model,y,amb,q,k,H,kind);sd=np.sqrt(np.diag(V))
                for j,target in enumerate(TARGETS):rows.append(dict(period=period,split=split,horizon=H,origin=str(a.index[k]),target=target,method=kind,observed=y[k+H,j],mean=mu[j],sd=sd[j]))
    return pd.DataFrame(rows)

def main():
    a,_,_=load('data/raw');out=Path('results/v042');allrows=[];pars=[]
    for month in range(5,13):
        start=pd.Timestamp(2024,month,1);cal=start-pd.offsets.MonthBegin(1);end=start+pd.offsets.MonthBegin(1);train=a.index<cal;validation=(a.index>=cal)&(a.index<start);test=(a.index>=start)&(a.index<end);model=fit_model(a,train);period=start.strftime('%Y-%m');v=evaluate(a,model,validation,period,'calibration');t=evaluate(a,model,test,period,'evaluation');allrows+=[v,t]
        for j,k in enumerate(TARGETS):pars.append(dict(period=period,target=k,tau=model[0][j,0],offset=model[0][j,1],gain=model[0][j,2],innovation_ar=model[3][j]))
    d=pd.concat(allrows,ignore_index=True);d['z']=abs(d.observed-d['mean'])/d.sd;# pooling across origins per target/horizon within the prior month
    # Long horizons only 3-4 calibration endpoints/month: use calibration paths with pooling across horizons >=72 for stability? no: report small-sample explicitly.
    cal=d[d.split=='calibration'].groupby(['period','horizon','target','method']).z.agg(scale=lambda x:np.quantile(x,.9,method='higher'),cal_n='size').reset_index();d=d.merge(cal,on=['period','horizon','target','method'],how='left');d.to_csv(out/'rolling_predictions.csv',index=False);pd.DataFrame(pars).to_csv(out/'rolling_parameters.csv',index=False);rows=[]
    for key,g in d[d.split=='evaluation'].groupby(['horizon','target','method']):
        for mode,scale in [('raw',Z90),('previous_month_scaled',g.scale.to_numpy())]:
            y=g.observed.to_numpy();m=g['mean'].to_numpy();sd=g.sd.to_numpy();r=interval_metrics(y,m,m-scale*sd,m+scale*sd);rows.append(dict(zip(['horizon','target','method'],key),calibration=mode,min_calibration_cases=g.cal_n.min(),**r))
    metrics=pd.DataFrame(rows);metrics.to_csv(out/'rolling_metrics.csv',index=False);metrics.groupby(['horizon','method','calibration']).agg(mean_rmse=('rmse','mean'),mean_coverage=('coverage90','mean'),mean_width=('width90','mean'),mean_interval_score=('interval_score90','mean'),origins_per_sensor=('n','min'),minimum_month_calibration=('min_calibration_cases','min')).reset_index().to_csv(out/'rolling_macro_summary.csv',index=False);print(metrics.to_string(index=False),flush=True)
if __name__=='__main__':main()
