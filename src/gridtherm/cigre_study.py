"""Deterministic CIGRE network qualification and 48-hour contingency replay."""
from pathlib import Path
import json
from itertools import product
import numpy as np
import pandas as pd
from .cigre_mv import *
from .network_dispatch import BASE,steady_rises,HOT_MAX,OIL_MAX,K_MAX

TOPOLOGIES={
 'stock':Topology(), 'meshed':Topology(ties=(True,True,True)),
 'T1_open':Topology((False,True)), 'T2_open':Topology((True,False)),
 'T1_restore':Topology((False,True),(False,False,True)),
 'T2_restore':Topology((True,False),(False,False,True)),
 'line_2_open':Topology(failed_lines=(1,)),
 'line_2_restore':Topology(ties=(False,False,True),failed_lines=(1,)),
 'blackout':Topology((False,False)),
}
RADIUS=.16

def connected_demand(d,top):
    out=np.asarray(d,complex).copy();out[~np.isin(np.arange(1,15),circuit(top).ids)]=0;return out

def case_generator(n=24,seed=6505):
    rng=np.random.default_rng(seed)
    for name,top in TOPOLOGIES.items():
        c=circuit(top)
        if not len(c.ids):yield name,top,0,'blackout',np.zeros(14,complex);continue
        for j in range(n):
            p=DEMAND.real*rng.uniform(.25,1.35,14)+rng.uniform(0,.15,14)
            q=DEMAND.imag*rng.uniform(.15,1.6,14)+rng.uniform(-.1,.15,14)
            if j%4==3:p[[4,7,9]]=-rng.uniform(0,.3,3)
            s=connected_demand(p+1j*q,top);A,b,_=bounds(s,top,RADIUS)
            assert min(b)>-1e-8
            a=A@np.ones(14);upper=min(b[a>1e-12]/a[a>1e-12],default=1.)
            scale=upper*(.999999 if j%2==0 else rng.uniform(.05,.95))
            yield name,top,j,'boundary' if j%2==0 else 'interior',s*scale

def audit(n=24):
    rows=[]
    for name,top,j,kind,s in case_generator(n):
        r,bad=check(s,top);f=solve(s,top,'fixed');c=circuit(top);A,b,_=bounds(s,top,RADIUS)
        rows.append(dict(topology=name,case=j,kind=kind,energised_buses=len(c.ids),p_mw=s.real.sum(),q_mvar=s.imag.sum(),voltage_error=max(abs(r['v']-f['v'])),current_error=max(abs(r['current']-f['current'])),slack_error=abs(r['slack']-f['slack']),residual=r['residual'],balance=r['balance'],certificate_residual=max(A@np.ones(14)-b,default=0),failed=bad or not f['ok']))
    return pd.DataFrame(rows)

def thermal_step(state,k,ambient,available):
    o,g=steady_rises(k);eq=np.array([ambient+1.08*o,1.10*g]) if available else np.array([ambient,0.])
    tr=eq+(state-eq)*np.exp(-np.arange(0,61,15)[:,None]*BASE.rates()[:2]);peak=np.maximum(tr[:-1],tr[1:]);return tr[-1],float(peak[:,0].max()),float(peak.sum(axis=1).max())

def cap(state,ambient,available,dynamic):
    if not available:return 0.
    hi=K_MAX if dynamic else 1.;lo=0.
    def safe(k):
        _,o,h=thermal_step(state,k,ambient,True);return o<=OIL_MAX and h<=HOT_MAX
    if safe(hi):return hi
    if not safe(lo):raise RuntimeError('initial thermal state already infeasible')
    for _ in range(32):
        m=(hi+lo)/2
        if safe(m):lo=m
        else:hi=m
    return lo

def replay(weather,event,policy):
    ambient0={'cold':-5.,'mild':18.,'hot':34.}[weather]
    o,g=steady_rises(.55);state=np.tile([ambient0+1.08*o,1.10*g],(2,1));rows=[]
    for t in range(48):
        h=t%24;ambient=ambient0+3*np.cos(2*np.pi*(h-15)/24)
        factor=.63+.30*np.exp(-((h-8)/3)**2)+.55*np.exp(-((h-18)/4)**2)
        demand=DEMAND*factor
        av=(True,True);ties=(False,False,False);failed=()
        if 28<=t<36:
            if event=='T1':av=(False,True)
            if event=='T2':av=(True,False)
            if event=='line':failed=(1,)
            if policy!='static_no_restore':
                if event in ('T1','T2'):ties=(False,False,True)
                if event=='line':ties=(False,False,True)
        top=Topology(av,ties,failed);c=circuit(top);limits=c.limit.copy()
        for i in range(2):limits[2*i:2*i+2]=cap(state[i],ambient,av[i],policy=='thermal_restore')
        f,e=dispatch(demand,top,RADIUS,limits);r,bad=check(demand*f,top,limits);oil=[];hot=[]
        for i in range(2):
            state[i],o,hp=thermal_step(state[i],max(r['current'][2*i:2*i+2]),ambient,av[i]);oil.append(o);hot.append(hp)
        rows.append(dict(weather=weather,event=event,policy=policy,hour=t,ambient=ambient,requested_mw=demand.real.sum(),served_mw=(demand.real*f).sum(),ens_mwh=(demand.real*(1-f)).sum(),min_v=min(r['vm'][c.ids],default=np.nan),max_line_loading=max(r['current'][4:]/c.limit[4:]),max_trafo_current=max(r['current'][:4]),peak_oil=max(oil),peak_hot=max(hot),certificate_residual=e,electrical_violation=bad,thermal_violation=max(oil)>OIL_MAX+1e-7 or max(hot)>HOT_MAX+1e-7))
    return rows

def main():
    out=Path('results/v065');out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,top in TOPOLOGIES.items():
        c=circuit(top);s=connected_demand(DEMAND,top);r=solve(s,top);f,e=dispatch(DEMAND,top,RADIUS);rp,bad=check(DEMAND*f,top)
        rows.append(dict(topology=name,energised_buses=len(c.ids),raw_connected_mw=s.real.sum(),raw_converged=r['ok'],raw_min_v=min(r['vm'][c.ids],default=np.nan) if r['ok'] else np.nan,raw_max_line_loading=max(r['current'][4:]/c.limit[4:]) if r['ok'] else np.nan,raw_max_trafo_loading=max(r['current'][:4]) if r['ok'] else np.nan,served_mw=(DEMAND.real*f).sum(),cert_min_v=min(rp['vm'][c.ids],default=np.nan),cert_max_line_loading=max(rp['current'][4:]/c.limit[4:]),cert_max_trafo_loading=max(rp['current'][:4]),cert_violation=bad))
    base=pd.DataFrame(rows);base.to_csv(out/'topologies.csv',index=False);print(base.to_string(index=False),flush=True)
    a=audit();a.to_csv(out/'certificate_audit.csv',index=False);print('Certificate audit:',len(a),'failed:',a.failed.sum(),flush=True)
    assert not a.failed.any() and a.voltage_error.max()<1e-7 and a.current_error.max()<1e-7 and a.certificate_residual.max()<1e-7
    rows=[]
    for w,event in product(('cold','mild','hot'),('none','T1','T2','line')):
        for pol in ('static_no_restore','static_restore','thermal_restore'):rows.extend(replay(w,event,pol))
        print('Completed',w,event,flush=True)
    h=pd.DataFrame(rows);h.to_csv(out/'hourly.csv',index=False);s=h.groupby(['weather','event','policy']).agg(ens_mwh=('ens_mwh','sum'),peak_hot=('peak_hot','max'),peak_oil=('peak_oil','max'),electrical_violations=('electrical_violation','sum'),thermal_violations=('thermal_violation','sum')).reset_index();s.to_csv(out/'scenario_metrics.csv',index=False)
    summary=s.groupby('policy').agg(mean_ens_mwh=('ens_mwh','mean'),peak_hot=('peak_hot','max'),peak_oil=('peak_oil','max'),electrical_violations=('electrical_violations','sum'),thermal_violations=('thermal_violations','sum')).reset_index();summary.to_csv(out/'summary.csv',index=False);print(summary.to_string(index=False),flush=True)
    assert not h.electrical_violation.any() and not h.thermal_violation.any()
    meta=dict(external_pandapower_executed=False,seed=6505,certificate_cases=len(a),hourly_cases=len(h),radius=RADIUS,source='pandapower v3.3.0 networks/cigre_networks.py, create_cigre_network_mv(with_der=False)',max_voltage_solver_error=float(a.voltage_error.max()),max_current_solver_error=float(a.current_error.max()),max_balance_error=float(a.balance.max()));(out/'audit.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':main()
