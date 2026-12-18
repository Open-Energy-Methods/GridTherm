"""v0.3: reduced triangular thermal surrogate and annual force estimation.
Annual targets are measured; no published calculated inputs enter the candidates.
No equipment rating or physical stiffness inference.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.optimize import least_squares, lsq_linear
from .thermal import discretize
from .qualification import sim, names
from .data import load, event_labels, energised, metrics
from .mechanics import spring_response

def reduced_matrices(p):
    a,c,g0,g1,g2=np.asarray(p,float)
    if not np.all(np.isfinite(p)) or min(p)<=0: raise ValueError('positive coefficients required')
    return np.array([[-a,0],[c,-c]]),np.array([[a,g0,g1],[0,0,g2]])

def reduced_sim(p,u,x0,dt):
    A,B=reduced_matrices(p); D,E=discretize(A,B,dt)
    u=np.asarray(u); f=u[:-1]@E.T; x=np.empty((len(u),2));x[0]=x0
    x[1:,0],_=lfilter([1.],[1.,-D[0,0]],f[:,0],zi=[D[0,0]*x0[0]])
    x[1:,1],_=lfilter([1.],[1.,-D[1,1]],f[:,1]+D[1,0]*x[:-1,0],zi=[D[1,1]*x0[1]])
    return x

def thermal_study(t,prior):
    q=t.iloc[::5]; h=q.index.total_seconds().to_numpy()/3600; y=q[['top_oil_c','lv_hot_c']].to_numpy(); cut=np.searchsorted(h,192); dt=1/12
    ev=event_labels(t); u=np.c_[q.ambient_c,energised(h,ev),(q.power_mva/40)**2];mask=np.isfinite(y[:cut]);
    old=np.array(list(prior['M2_coupled']['parameters'].values())); p0=np.delete(old,1)
    def residual(z): return (reduced_sim(np.exp(z),u[:cut],y[0],dt)-y[:cut])[mask]
    r=least_squares(residual,np.log(p0),bounds=(np.log(1e-4),np.log(200.)),ftol=1e-10,xtol=1e-10)
    p=np.exp(r.x); s=np.linalg.svd(r.jac,compute_uv=False); rows=[]
    for name,pv,solver in [('M2',old,lambda p,u,x,dt:sim('M2_coupled',p,u,x,dt)),('M2R',p,reduced_sim)]:
        for variant in ['nominal','O8_on']:
            uv=u.copy();uv[:,1]=energised(h,ev,o8_on=variant=='O8_on')
            pred=solver(pv,uv[cut:],y[cut],dt)
            for k,target in enumerate(['top_oil','lv_hot']): rows.append(dict(model=name,variant=variant,target=target,**metrics(pred[1:,k],y[cut+1:,k])))
    return rows,dict(parameters=dict(zip(['a','c','g0','g1','g2'],p.tolist())),condition=float(s[0]/s[-1]),singular_values=s.tolist(),rss=float(2*r.cost),success=bool(r.success),original_rss=prior['M2_coupled']['rss'],original_condition=prior['M2_coupled']['condition'])

def causal_filter(values,index,tau):
    """Previous-sample ZOH; reset at gaps, never bridge missing hours."""
    v=np.asarray(values,float); out=np.empty_like(v);out[0]=v[0]; a=np.exp(-1/tau)
    for i in range(1,len(v)):
        out[i]=a*out[i-1]+(1-a)*v[i-1] if index[i]-index[i-1]==pd.Timedelta(hours=1) and np.isfinite(out[i-1]+v[i-1]) else v[i]
    return out

def design(a,kind,tau=24):
    # Center temperature features at fixed reference 20 C, not a future statistic.
    w=(a.hv_mid_c+a.lv_mid_c).to_numpy()/2-20
    o=a.top_oil_c.to_numpy()-20; b=a.bottom_oil_c.to_numpy()-20
    if kind=='ambient_current': return np.c_[np.ones(len(a)),a.ambient_c-20,(a.current_a/40)**2]
    if kind=='winding_only':return np.c_[np.ones(len(a)),w]
    if kind=='instant_diff':return np.c_[np.ones(len(a)),w,-o]
    core=causal_filter(o,a.index,tau)
    if kind=='lag_diff':return np.c_[np.ones(len(a)),w,-core]
    if kind=='lag_two_oil':return np.c_[np.ones(len(a)),w,-causal_filter((o+b)/2,a.index,tau)]
    if kind=='piecewise':return np.c_[np.ones(len(a)),w,-core,np.maximum(w,0),-np.maximum(core,0)]
    raise ValueError(kind)

def fit_force(X,y,train,kind):
    mask=train&np.isfinite(y)&np.isfinite(X).all(1); Xf=X[mask]; yf=y[mask]
    if kind=='ambient_current': return np.linalg.lstsq(Xf,yf,rcond=None)[0]
    # All coefficients except offset nonnegative; negative structural proxy column already signed.
    lo=np.r_[-np.inf,np.zeros(X.shape[1]-1)];hi=np.full(X.shape[1],np.inf)
    return lsq_linear(Xf,yf,bounds=(lo,hi),tol=1e-11).x

def force_study(a,c):
    y=a.clamp_kn.to_numpy(); ix=a.index;train=ix<pd.Timestamp('2024-07-01');val=(ix>=pd.Timestamp('2024-07-01'))&(ix<pd.Timestamp('2024-10-01'));test=ix>=pd.Timestamp('2024-10-01')
    splits={'train':train,'validation':val,'evaluation':test}; candidates=[]; params={}; predictions=pd.DataFrame({'measured_kn':y,'split':np.select([train,val],['train','validation'],default='evaluation')},index=ix)
    for kind in ['ambient_current','winding_only','instant_diff','lag_diff','lag_two_oil','piecewise']:
        for tau in ([2,6,12,24,48,96] if kind.startswith('lag') or kind=='piecewise' else [24]):
            X=design(a,kind,tau); p=fit_force(X,y,train,kind); pred=X@p; name=f'{kind}_{tau}' if kind.startswith('lag') or kind=='piecewise' else kind
            candidates.append((metrics(pred[val],y[val])['mae'],name,kind,tau,p,pred,X))
    # Select by validation MAE, no refit and no evaluation target inspection before selection.
    best=min(candidates,key=lambda v:v[0]);rows=[]
    for _,name,kind,tau,p,pred,X in candidates:
        params[name]={'coefficients':p.tolist(),'tau_h':tau,'design_rank':int(np.linalg.matrix_rank(X[train]))}
        predictions[name]=pred
        # All candidate validation metrics; evaluation only selected model and fixed comparators.
        for split in ['train','validation']+(['evaluation'] if name==best[1] or kind in ('ambient_current','winding_only','instant_diff') else []):
            m=splits[split];rows.append(dict(model=name,split=split,**metrics(pred[m],y[m])))
    pub=c.clamp_change_kn.to_numpy()+a.clamp_kn.dropna().iloc[0]; constant=np.full(len(y),np.nanmean(y[train]));
    for name,pred in [('published_initial_offset',pub),('train_mean',constant)]:
        predictions[name]=pred
        for split,m in splits.items():rows.append(dict(model=name,split=split,**metrics(pred[m],y[m])))
    _,name,kind,tau,p,pred,X=best
    # range check by feature, not proof of joint support
    xmin=X[train].min(0);xmax=X[train].max(0);outside=np.any((X<xmin-1e-10)|(X>xmax+1e-10),axis=1);predictions['selected_outside_train_range']=outside
    m=test&np.isfinite(y)
    # daily range agreement, complete paired days only
    d=pd.DataFrame({'obs':y[m],'pred':pred[m]},index=ix[m]).resample('D').agg(['min','max','count']);d=d[d[('obs','count')]==24]
    dr=(d[('pred','max')]-d[('pred','min')])-(d[('obs','max')]-d[('obs','min')])
    return rows,predictions,dict(selected=name,selection='validation MAE, fixed train fit',parameters=params,counts={k:int((v&np.isfinite(y)).sum()) for k,v in splits.items()},outside_train_range_evaluation=int((m&outside).sum()),evaluation_complete_days=len(d),daily_range_mae_kn=float(abs(dr).mean()),daily_range_bias_kn=float(dr.mean()))

def independent_spring(B,k,d):
    """Independent element assembly (not DynaSpring). Anchor node zero."""
    n=B.shape[0];K=np.zeros((n,n));rhs=np.zeros(n);edges=[]
    for j in range(len(k)):
        i=int(np.where(B[:,j]==-1)[0][0]);l=int(np.where(B[:,j]==1)[0][0]);edges.append((i,l));K[i,i]+=k[j];K[l,l]+=k[j];K[i,l]-=k[j];K[l,i]-=k[j];rhs[i]-=k[j]*d[j];rhs[l]+=k[j]*d[j]
    x=np.r_[0,np.linalg.solve(K[1:,1:],rhs[1:])];f=np.array([k[j]*(x[l]-x[i]-d[j]) for j,(i,l) in enumerate(edges)])
    return x,f

def spring_audit():
    rng=np.random.default_rng(42);errs=[]
    for _ in range(100):
        n=8;edges=[(i,i+1) for i in range(n-1)]+[(0,3),(2,6),(4,7)];B=np.zeros((n,len(edges)))
        for j,(i,l) in enumerate(edges): B[i,j]=-1;B[l,j]=1
        k=np.exp(rng.uniform(np.log(1e5),np.log(1e8),len(edges)));d=rng.uniform(-.001,.001,len(edges));x,f=spring_response(B,k,d);xx,ff=independent_spring(B,k,d);errs.append([np.max(abs(x-xx)),np.max(abs(f-ff)),np.max(abs(B@f))])
    return dict(cases=len(errs),max_displacement_difference_m=float(np.max(errs,axis=0)[0]),max_force_difference_N=float(np.max(errs,axis=0)[1]),max_equilibrium_residual_N=float(np.max(errs,axis=0)[2]))

def main():
    import matplotlib.pyplot as plt
    out=Path('results/v030');out.mkdir(parents=True,exist_ok=True); a,c,t=load('data/raw');prior=json.loads(Path('results/v020/identifiability.json').read_text());tr,diag=thermal_study(t,prior);fr,pred,fd=force_study(a,c);mech=spring_audit();pd.DataFrame(tr).to_csv(out/'thermal_reduction.csv',index=False);pd.DataFrame(fr).to_csv(out/'force_metrics.csv',index=False);pred.to_csv(out/'force_predictions.csv');(out/'diagnostics.json').write_text(json.dumps(dict(thermal=diag,force=fd,spring=mech),indent=2));
    fig,ax=plt.subplots(figsize=(12,5));ax.plot(pred.index,pred.measured_kn,label='Measured',lw=.8);ax.plot(pred.index,pred[fd['selected']],label=fd['selected'],lw=.8);ax.axvline(pd.Timestamp('2024-07-01'),ls='--');ax.axvline(pd.Timestamp('2024-10-01'),ls='--');ax.set_ylabel('Clamping force [kN]');ax.legend();fig.autofmt_xdate();fig.tight_layout();fig.savefig(out/'force.png',dpi=150);plt.close(fig)
    print(pd.DataFrame(tr).to_string(index=False));print(diag);print(fd['selected'],fd['counts'],fd['outside_train_range_evaluation']);print(pd.DataFrame(fr).query("split=='evaluation'").to_string(index=False));print(mech)
if __name__=='__main__':main()
