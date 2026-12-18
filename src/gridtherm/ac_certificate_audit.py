"""Numerical stress test of the restriction and worst-case thermal replay."""
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from .ac_dispatch import circuit,coefficients,cert_bounds,scenarios,initial,steady_rises,BASE,PF,RATED_MVA,VMIN,VMAX,TIE_I_MAX,power_flow,HOT_MAX,OIL_MAX

def fixed_point(p,av,tie):
    con,Z,H=circuit(*map(bool,av),bool(tie));s=np.array(p)*(1+1j*np.tan(np.arccos(PF)))/RATED_MVA;v=np.ones(2,complex)
    for i in range(200):
        new=1-Z@np.conj(s/v)
        if np.max(abs(new-v))<1e-13:v=new;break
        v=new
    else:raise RuntimeError('fixed point did not converge')
    return v,abs(H@np.conj(s/v)),i+1

def random_audit(n=100):
    rng=np.random.default_rng(611);rows=[]
    for a,b,t in product([False,True],repeat=3):
        av=np.array([a,b]);con,Z,H=circuit(a,b,t)
        for radius in [.08,.10,.12]:
            _,A,L,C,T,_=coefficients(av,t,radius)
            for j in range(n):
                p=rng.uniform(0,20,2)*con
                scale=max(1.,max(A@p)/(radius*(1-radius)),max(L@p)/(1-VMIN),max(C[:2]@p)/1.3,(max(T@p) if a and b else C[2]@p)/TIE_I_MAX)
                p=p/scale*(.25+.75*rng.random() if j%2 else 1.)
                bounds=cert_bounds(p,av,t,radius);v,i,it=fixed_point(p,av,t);pf=power_flow(p,av,t)
                rows.append(dict(T1=a,T2=b,tie=t,radius=radius,case=j,pA=p[0],pB=p[1],iterations=it,root_ok=pf['ok'],disk_excess=max(abs(v[con]-1)-radius,default=-radius),lower_voltage_excess=max(bounds['voltage_lower'][con]-abs(v[con]),default=0.),upper_voltage_excess=max(abs(v[con])-bounds['voltage_upper'],default=0.),current_bound_excess=max(i[:2]-bounds['transformer_upper']),tie_bound_excess=i[2]-bounds['tie_upper'],root_current_diff=max(abs(i-pf['currents'])),root_voltage_diff=max(abs(abs(v[con])-pf['voltages'][con]),default=0.),constraint_violation=bool(np.any(abs(v[con])<VMIN-1e-9) or np.any(abs(v[con])>VMAX+1e-9) or max(i[:2])>1.3+1e-9 or i[2]>TIE_I_MAX+1e-9)))
    return pd.DataFrame(rows)

def thermal_corner(hourly):
    meta={s.id:s for s in scenarios()};rows=[]
    for (sid,policy),group in hourly[hourly.policy!='ac_thermal_nominal'].groupby(['scenario','policy']):
        s=meta[sid];state=initial(s.ambient[0]);hotmax=-np.inf;oilmax=-np.inf
        for row in group.sort_values('hour').itertuples():
            t=row.hour
            for z,k in enumerate([row.k_A,row.k_B]):
                o,g=steady_rises(k);o,g=(o,g) if s.available[t,z] else (0.,0.);eq=np.array([s.ambient[t]+1.08*o,1.10*g]);tr=eq+(state[z]-eq)*np.exp(-np.arange(61)[:,None]*BASE.rates()[:2]);state[z]=tr[-1];hotmax=max(hotmax,tr.sum(1).max());oilmax=max(oilmax,tr[:,0].max())
        rows.append(dict(scenario=sid,policy=policy,peak_hot_C=hotmax,peak_oil_C=oilmax,violation=hotmax>HOT_MAX+1e-7 or oilmax>OIL_MAX+1e-7))
    return pd.DataFrame(rows)

if __name__=='__main__':
    out=Path('results/v061');a=random_audit();b=thermal_corner(pd.read_csv(out/'hourly.csv'));a.to_csv(out/'certificate_random_audit.csv',index=False,float_format='%.10g');b.to_csv(out/'thermal_corner_audit.csv',index=False,float_format='%.10g');print('random cases',len(a),'root failures',int((~a.root_ok).sum()),'constraint violations',int(a.constraint_violation.sum()));print(a.filter(regex='excess|diff').max());print('worst heating cases',len(b),'violations',b.violation.sum(),'peak hotspot',b.peak_hot_C.max(),'peak oil',b.peak_oil_C.max());assert a.root_ok.all() and not a.constraint_violation.any() and a.filter(regex='excess|diff').max().max()<1e-7 and not b.violation.any()
