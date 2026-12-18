"""Independent admittance replay and randomized P/Q certificate stress tests."""
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import root
from .forecast_dispatch import (pq_coeff,pq_flow,R,VMIN,VMAX,TIE_I_MAX,ZT,ZTIE,RATED_MVA,K_MAX,Policy,replay,scenarios)

def apparent_upper(p,q):
    theta=(np.arange(4)+.5)*np.pi/8
    return np.max((np.asarray(p)[...,None]*np.cos(theta)+np.asarray(q)[...,None]*np.sin(theta))/np.cos(np.pi/16),axis=-1)

def certificate(p,q,av,tie,tight):
    con,A,L,U,C,T=pq_coeff(bool(av[0]),bool(av[1]),bool(tie));w=np.r_[p,q]
    m=apparent_upper(p,q) if tight else np.asarray(p)+q
    err=A[:,:2]@m*R/(1-R);D=L-A*R/(1-R);Habs=C[:,:2]*VMIN
    tie_err=Habs[2]*R/VMIN
    tie_bound=max((T[2]-np.r_[tie_err,tie_err])@w)+tie_err@m
    disk=A[:,:2]@m;lower=1-D@w-err;upper=np.sqrt((1-D@w+err)**2+R**2);current=Habs[:2]@m/VMIN
    ratios=np.r_[disk[con]/(R*(1-R)),(1-lower[con])/(1-VMIN),(-D@w+err)[con]/(np.sqrt(VMAX**2-R**2)-1),current/K_MAX,tie_bound/TIE_I_MAX]
    return dict(con=con,disk=disk,lower=lower,upper=upper,current=current,tie=tie_bound,max_ratio=max(ratios,default=0.))

def nodal_reference(p,q,av,tie):
    """Independent Ybus assembly and nodal complex-power residual formulation."""
    av=np.asarray(av,bool);con=av.copy()
    if tie and av.any():con[:]=True
    edges=[(0,j+1,ZT,j) for j in range(2) if av[j]]
    if tie and con.all():edges.append((1,2,ZTIE,2))
    Y=np.zeros((3,3),complex)
    for i,j,z,k in edges:
        y=1/z;Y[i,i]+=y;Y[j,j]+=y;Y[i,j]-=y;Y[j,i]-=y
    ids=np.flatnonzero(con)+1;n=len(ids);target=-(np.asarray(p)+1j*np.asarray(q))[con]/RATED_MVA
    def voltage(x):
        v=np.zeros(3,complex);v[0]=1;v[ids]=x[:n]+1j*x[n:];return v
    def f(x):
        v=voltage(x);delta=(v*np.conj(Y@v))[ids]-target;return np.r_[delta.real,delta.imag]
    if n:
        sol=root(f,np.r_[np.ones(n),np.zeros(n)],tol=1e-11);v=voltage(sol.x);err=max(abs(f(sol.x)))
    else:v=voltage(np.array([]));err=0.
    k=np.zeros(3)
    for i,j,z,l in edges:k[l]=abs((v[i]-v[j])/z)
    return abs(v[1:]),k,err

def random_audit(n=100,seed=628):
    rng=np.random.default_rng(seed);rows=[]
    for a,b,tie in product([False,True],repeat=3):
        av=np.array([a,b]);con=pq_coeff(a,b,tie)[0]
        for j in range(n):
            p=rng.uniform(.01,16.,2)*con;q=rng.uniform(0.,10.,2)*con
            old=certificate(p,q,av,tie,False);new=certificate(p,q,av,tie,True)
            for tight,cert in [(False,old),(True,new)]:
                scale=(rng.uniform(.1,.99) if j%2 else .999999)/max(cert['max_ratio'],1e-12) if con.any() else 0.
                pp=p*scale;qq=q*scale;c=certificate(pp,qq,av,tie,tight);r=pq_flow(pp,qq,av,tie);v,k,err=nodal_reference(pp,qq,av,tie)
                rows.append(dict(a=a,b=b,tie=tie,case=j,tight=tight,cert_ratio=c['max_ratio'],old_ratio=old['max_ratio'],new_ratio=new['max_ratio'],voltage_diff=max(abs(v[con]-r['v'][con]),default=0.),current_diff=max(abs(k-r['k'])),nodal_residual=err,voltage_lower_excess=max(c['lower'][con]-v[con],default=0.),voltage_upper_excess=max(v[con]-c['upper'][con],default=0.),current_excess=max(k[:2]-c['current']),tie_excess=k[2]-c['tie'],physical_violation=not r['ok'] or any(v[con]<VMIN-1e-8) or any(v[con]>VMAX+1e-8) or max(k[:2])>K_MAX+1e-8 or k[2]>TIE_I_MAX+1e-8))
    return pd.DataFrame(rows)

def corner_one(s):
    s.oil_scale[:]=1.08;s.winding_scale[:]=1.10
    h,d=replay(s,Policy('corner_tight_PQ',tight=True))
    return dict(scenario=s.id,weather=s.weather,event=s.event,hours=len(h),thermal_hours=int(h.thermal_violation.sum()),electrical_hours=int(h.electrical_violation.sum()),peak_hot=float(h.max_hot_C.max()),peak_oil=float(h.max_oil_C.max()),bound_error=float(h.thermal_bound_error.max()),ens_mwh=float(h.ens_mwh.sum()+d.flex_missed.sum()))

def main():
    from concurrent.futures import ProcessPoolExecutor
    out=Path('results/v062');out.mkdir(parents=True,exist_ok=True);d=random_audit();d.to_csv(out/'pq_certificate_audit.csv',index=False,float_format='%.10g');assert not d.physical_violation.any() and d.filter(regex='diff|excess').max().max()<1e-7
    with ProcessPoolExecutor(max_workers=2) as pool:c=pd.DataFrame(pool.map(corner_one,scenarios(12)))
    c.to_csv(out/'thermal_corner_audit.csv',index=False,float_format='%.10g');print(c.to_string(index=False));print(d.filter(regex='diff|excess').max());assert not c.thermal_hours.any() and not c.electrical_hours.any()
if __name__=='__main__':main()
