"""Exploratory qualification on the previously viewed 2023 development holdout."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import lfilter
from .thermal import matrices,discretize
from .data import load,event_labels,energised,metrics

# top oil, LV hot sensor proxy, latent core, bottom oil, HV hot sensor proxy
SPECS={'M3_core':(3,[(0,1),(0,2)],[0],[(2,1),(1,2),(0,2)]),
'M4_two_oil':(4,[(0,2),(0,3),(3,1)],[0,3],[(2,1),(1,2),(0,2)]),
'M5_two_windings':(5,[(0,2),(0,3),(3,1),(3,4)],[0,3],[(2,1),(1,2),(4,2),(0,2)])}
TARGETS=['top_oil_c','lv_hot_c',None,'bottom_oil_c','hv_hot_c']
LO,HI=np.log(1e-4),np.log(200.)
def network(name,p):
    p=np.asarray(p,float)
    if np.any(~np.isfinite(p)) or np.any(p<=0): raise ValueError('positive coefficients required')
    if name in ('M1_independent','M2_coupled'):return matrices(p,name=='M2_coupled')
    n,edges,cooling,heat=SPECS[name]
    if len(p)!=2*len(edges)+len(cooling)+len(heat):raise ValueError('parameter count')
    A=np.zeros((n,n));B=np.zeros((n,3));k=0
    for i,j in edges:
        A[i,j]=p[k];A[j,i]=p[k+1];A[i,i]-=p[k];A[j,j]-=p[k+1];k+=2
    for i in cooling:A[i,i]-=p[k];B[i,0]=p[k];k+=1
    for i,j in heat:B[i,j]=p[k];k+=1
    return A,B

def names(name):
    if name=='M1_independent':return ['a','c','g0','g1','g3','g2']
    if name=='M2_coupled':return ['a','b','c','g0','g1','g2']
    n,e,c,h=SPECS[name]
    return [s for i,j in e for s in (f'r{i}_from_{j}',f'r{j}_from_{i}')]+[f'cool_{i}' for i in c]+[f'g{i}_input{j}' for i,j in h]

def sim(name,p,u,x0,dt):
    A,B=network(name,p);D,E=discretize(A,B,dt);eig,V=np.linalg.eig(D);W=np.linalg.inv(V);z0=W@x0
    f=(u[:-1]@E.T)@W.T;z=np.empty((len(u),len(x0)),dtype=np.result_type(eig,float));z[0]=z0
    for i,r in enumerate(eig):z[1:,i],_=lfilter([1.],[1.,-r],f[:,i],zi=[r*z0[i]])
    return np.real_if_close(z@V.T).real

def init(name,y):
    n=2 if name.startswith(('M1','M2')) else SPECS[name][0];x=np.full(n,y[0])
    for i in range(n):
        if TARGETS[i] and np.isfinite(y[i]):x[i]=y[i]
    return x

def fit(name,u,y,dt,idx,starts=3,initial=None,fixed=None):
    rng=np.random.default_rng(20261217);n=len(names(name));x0=init(name,y[0]);target=y[:,idx];mask=np.isfinite(target)
    if name=='M1_independent':base=np.log([.08,.5,1.2,2,1,25])
    elif name=='M2_coupled':base=np.log([.08,.12,.5,1.2,2,25])
    else:
        _,e,c,h=SPECS[name];base=np.log([.2,.5]*len(e)+[.1]*len(c)+[1 if j==1 else 20 for i,j in h])
    if initial is not None:base=np.log(initial)
    free=np.arange(n) if fixed is None else np.delete(np.arange(n),fixed[0])
    def expand(v):
        a=base.copy();a[free]=v
        if fixed is not None:a[fixed[0]]=np.log(fixed[1])
        return a
    def residual(v):return (sim(name,np.exp(expand(v)),u,x0,dt)[:,idx]-target)[mask]
    rr=[]
    for i in range(starts):
        st=np.clip(base[free]+(rng.normal(0,1.5,len(free)) if i else 0),LO+1e-8,HI-1e-8)
        r=least_squares(residual,st,bounds=(LO,HI),max_nfev=180,ftol=1e-8,xtol=1e-8);rr.append((r,np.exp(expand(r.x))))
    r,p=min(rr,key=lambda z:z[0].cost);return r,p,rr

def replay(name,p,u,y,dt,cut,idx):
    tr=sim(name,p,u[:cut+1],init(name,y[0]),dt);x=tr[-1].copy()
    for i in idx:
        if np.isfinite(y[cut,i]):x[i]=y[cut,i]
    return tr[:-1],sim(name,p,u[cut:],x,dt)

def main(root='data/raw',out='results/v020'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);a,c,t=load(root);ev=event_labels(t);q=t.iloc[::5];h=q.index.total_seconds().to_numpy()/3600;dt=1/12;cut=np.searchsorted(h,192)
    y=np.column_stack([q[k].to_numpy() if k else np.full(len(q),np.nan) for k in TARGETS]);
    def inputs(s=0,o=False):return np.c_[q.ambient_c,energised(h,ev,s,o),(q.power_mva/40)**2]
    u=inputs();rows=[];diags={};starts=[];preds=pd.DataFrame({'elapsed_h':h,'split':np.where(h<192,'train','development_holdout')});profiles=[];sensitivity=[];best={}
    for name in ['M1_independent','M2_coupled',*SPECS]:
        n=2 if name.startswith(('M1','M2')) else SPECS[name][0];idx=[i for i in range(n) if TARGETS[i]]
        r,p,rr=fit(name,u[:cut],y[:cut],dt,idx);best[name]=(p,idx);_,s,v=np.linalg.svd(r.jac,full_matrices=False)
        diags[name]=dict(parameters=dict(zip(names(name),p.tolist())),singular_values=s.tolist(),condition=float(s[0]/s[-1]) if s[-1]>0 else None,relative_rank_1e_6=int(sum(s>s[0]*1e-6)),weakest_log_direction=dict(zip(names(name),v[-1].tolist())),at_bounds=[nm for nm,x in zip(names(name),np.log(p)) if min(x-LO,HI-x)<1e-4],rss=float(2*r.cost),success=bool(r.success))
        for j,(ri,pi) in enumerate(rr):starts.append(dict(model=name,start=j,rss=2*ri.cost,success=ri.success,nfev=ri.nfev,parameters=json.dumps(dict(zip(names(name),pi.tolist())))))
        for variant,shift,o8 in [('nominal',0,False),('O8_on',0,True),('early',-2,False),('late',2,False)]:
            uv=inputs(shift,o8);pv=p if shift==0 else fit(name,uv[:cut],y[:cut],dt,idx,1,p)[1];tr,te=replay(name,pv,uv,y,dt,cut,idx)
            for i in idx:
                rows.append(dict(model=name,variant=variant,split='development_holdout',target=TARGETS[i],**metrics(te[1:,i],y[cut+1:,i])))
                if variant=='nominal':
                    rows.append(dict(model=name,variant=variant,split='train',target=TARGETS[i],**metrics(tr[1:,i],y[1:cut,i])));preds[name+'_'+TARGETS[i]]=np.r_[tr[:,i],te[:,i]]
        print(name,diags[name]['condition'],flush=True)
    name='M2_coupled';p,idx=best[name]
    for v in np.geomspace(1e-4,2,15):
        r,pv,_=fit(name,u[:cut],y[:cut],dt,idx,1,p,(1,v));profiles.append(dict(parameter='b',fixed_value=v,rss=2*r.cost,success=r.success))
    rng=np.random.default_rng(42)
    for name,(p,idx) in best.items():
        base=np.log(p);low=np.maximum(LO,base-np.log(2));high=np.minimum(HI,base+np.log(2))
        for j,nm in enumerate(names(name)):
            vals=[]
            for k in range(32):
                z=rng.uniform(low,high);z2=z.copy();z[j]=low[j];z2[j]=high[j];x0=init(name,y[0]);a1=sim(name,np.exp(z),u[:cut],x0,dt)[:,idx];a2=sim(name,np.exp(z2),u[:cut],x0,dt)[:,idx];vals.append(np.sqrt(np.mean((a2-a1)**2))/(high[j]-low[j]))
            sensitivity.append(dict(model=name,parameter=nm,mean_effect_K_per_log_unit=np.mean(vals),std_effect=np.std(vals,ddof=1),backgrounds=32))
    for k in [0,1,3,4]:preds['measured_'+TARGETS[k]]=y[:,k]
    for fn,records in [('metrics',rows),('multistart',starts),('profile',profiles),('screening',sensitivity)]:pd.DataFrame(records).to_csv(out/(fn+'.csv'),index=False)
    preds.to_csv(out/'predictions.csv',index=False);(out/'identifiability.json').write_text(json.dumps(diags,indent=2,allow_nan=False))
    ref=[]
    for cn,mn in [('top_oil_c','top_oil_c'),('bottom_oil_c','bottom_oil_c'),('hv_average_c','hv_mid_c'),('lv_average_c','lv_mid_c')]:ref.append(dict(calculated=cn,measured=mn,**metrics(c[cn],a[mn])))
    pd.DataFrame(ref).to_csv(out/'published_temperature_audit.csv',index=False)
    f=pd.DataFrame({'measured':a.clamp_kn-a.clamp_kn.dropna().iloc[0],'model':c.clamp_change_kn}).dropna();daily=f.resample('D').agg(['mean','min','max','count']);daily=daily[daily[('measured','count')]==24];dmean=daily[('model','mean')]-daily[('measured','mean')];drange=(daily[('model','max')]-daily[('model','min')])-(daily[('measured','max')]-daily[('measured','min')]);(out/'published_daily_force_audit.json').write_text(json.dumps(dict(complete_paired_days=len(daily),daily_mean_mae_kn=float(abs(dmean).mean()),daily_range_bias_kn=float(drange.mean()),daily_range_mae_kn=float(abs(drange).mean())),indent=2))
    print(pd.DataFrame(rows).query("variant=='nominal' and split=='development_holdout'").to_string(index=False),flush=True)
if __name__=='__main__':main()
