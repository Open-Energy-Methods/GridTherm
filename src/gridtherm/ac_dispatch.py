"""Sufficient AC feasibility restriction for synthetic v060 network (research only)."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from .network_dispatch import (LP,scenarios,initial,steady_rises,secants,KNOTS,BASE,RATED_MVA,PF,K_MAX,BPOWER,BENERGY,ETA,HOT_MAX,OIL_MAX)
from .network_ac_screen import ZT,ZTIE,VMIN,VMAX,TIE_I_MAX,power_flow

@dataclass(frozen=True)
class Policy:
    name:str
    dynamic:bool=True
    flexible:bool=True
    storage:bool=True
    envelope:bool=True
    radius:float=.10

POLICIES=(Policy('ac_static',False,False,False),Policy('ac_static_flex',False),Policy('ac_thermal',True,False,False),Policy('ac_thermal_nominal',envelope=False),Policy('ac_envelope_flex'),Policy('ac_envelope_r08',radius=.08),Policy('ac_envelope_r12',radius=.12))

@lru_cache(None)
def circuit(a,b,tie):
    av=np.array([a,b],bool);connected=av.copy()
    if tie and av.any():connected[:]=True
    ids=np.flatnonzero(connected)+1;edges=[]
    for j in range(2):
        if av[j]:edges.append((0,j+1,ZT,j))
    if tie and connected.all():edges.append((1,2,ZTIE,2))
    Y=np.zeros((3,3),complex)
    for i,j,z,k in edges:
        y=1/z;Y[i,i]+=y;Y[j,j]+=y;Y[i,j]-=y;Y[j,i]-=y
    Z=np.zeros((2,2),complex);H=np.zeros((3,2),complex)
    if len(ids):Z[np.ix_(ids-1,ids-1)]=np.linalg.inv(Y[np.ix_(ids,ids)])
    W=np.vstack([np.zeros((1,2),complex),Z])
    for i,j,z,k in edges:H[k]=(W[j]-W[i])/z
    return connected,Z,H

def coefficients(av,tie,r):
    if not 0<r<.2:raise ValueError('radius outside qualified range')
    connected,Z,H=circuit(bool(av[0]),bool(av[1]),bool(tie))
    c=(1-1j*np.tan(np.arccos(PF)))/RATED_MVA
    A=np.abs(Z*c);D=(Z*c).real
    if np.min(D)<-1e-12:raise ValueError('negative real drop coefficient')
    vmax=np.sqrt(1+(r*(1-r))**2)+r*r
    if vmax>VMAX:raise ValueError('voltage upper bound too large')
    lower=D+A*r/(1-r);curr=np.abs(H*c)/VMIN
    u=H[2]*c;u=u*np.exp(-1j*np.angle(u[np.argmax(abs(u))]));extra=abs(u)*r/VMIN
    tie_rows=np.array([a*u.real+b*u.imag+extra for a in [-1,1] for b in [-1,1]])
    return connected,A,lower,curr,tie_rows,vmax

def cert_bounds(p,av,tie,r=.10):
    p=np.asarray(p,float);con,A,L,C,T,upper=coefficients(av,tie,r)
    return dict(connected=con,disk=A@p,voltage_lower=1-L@p,voltage_upper=upper,transformer_upper=C[:2]@p,tie_upper=min(C[2]@p,max(T@p)))

def dispatch_day(ambient,demand,av,tie,init,soc0,policy):
    N=len(ambient);assert N==24;shape=(N,2);lp=LP();hours=np.arange(N)
    connected=np.array([circuit(bool(a),bool(b),bool(t))[0] for (a,b),t in zip(av,tie)])
    p=lp.var(shape,hi=30.*connected,cost=1e-5);k=lp.var(shape,hi=(K_MAX if policy.dynamic else 1.)*av,cost=1e-6)
    shed=lp.var(shape,lo=np.where(connected,0.,demand),hi=demand,cost=1.)
    allowed=(hours>=8)&(hours<22) if policy.flexible else (hours>=17)&(hours<22)
    flex=lp.var(shape,hi=allowed[:,None]*connected*(2. if policy.flexible else 1.));missed=lp.var((2,),hi=5.,cost=1.)
    ch=lp.var(shape,hi=BPOWER*connected if policy.storage else 0.,cost=1e-3);dis=lp.var(shape,hi=BPOWER*connected if policy.storage else 0.,cost=1e-3)
    soc=lp.var(shape,hi=BENERGY if policy.storage else 0.);ro=lp.var(shape,cost=1e-7);rg=lp.var(shape,cost=1e-7)
    oil=lp.var(shape,lo=-100.,hi=OIL_MAX);grad=lp.var(shape,hi=150.)
    ao,ag=np.exp(-60*BASE.rates()[:2]);mo,bo=secants(steady_rises(KNOTS)[0]*(1.08 if policy.envelope else 1.));mg,bg=secants(steady_rises(KNOTS)[1]*(1.10 if policy.envelope else 1.))
    for t in range(N):
        con,A,L,C,T,_=coefficients(av[t],tie[t],policy.radius)
        for z in range(2):
            if con[z]:
                lp.row(list(zip(p[t],A[z])),policy.radius*(1-policy.radius));lp.row(list(zip(p[t],L[z])),1-VMIN)
            lp.row(list(zip(p[t],C[z]))+[(k[t,z],-1.)],0.)
        for row in (T if av[t].all() else C[2:3]):lp.row(list(zip(p[t],row)),TIE_I_MAX)
    for z in range(2):
        lp.row([(flex[t,z],1.) for t in range(N)]+[(missed[z],1.)],5.,True);lp.row([(soc[-1,z],1.)],soc0[z],True)
        for t in range(N):
            lp.row([(p[t,z],1.),(shed[t,z],1.),(flex[t,z],-1.),(ch[t,z],-1.),(dis[t,z],1.)],demand[t,z],True)
            terms=[(soc[t,z],1.),(ch[t,z],-ETA),(dis[t,z],1/ETA)]
            if t:terms.append((soc[t-1,z],-1.))
            lp.row(terms,0. if t else soc0[z],True)
            for ind,m,b in [(ro,mo,bo),(rg,mg,bg)]:
                if av[t,z]:
                    for mm,bb in zip(m,b):lp.row([(k[t,z],mm),(ind[t,z],-1.)],-bb)
                else:lp.row([(ind[t,z],1.)],0.,True)
            for x,r,a,offset,ini in [(oil,ro,ao,ambient[t],init[z,0]),(grad,rg,ag,0.,init[z,1])]:
                terms=[(x[t,z],1.),(r[t,z],-(1-a))]
                if t:terms.append((x[t-1,z],-a))
                lp.row(terms,(1-a)*offset+(0. if t else a*ini),True)
            for left,right in zip((0.,.25,.5,.75),(.25,.5,.75,1.)):
                for u,v in [(left,left),(left,right),(right,left),(right,right)]:
                    a,b=ao**u,ag**v;terms=[(ro[t,z],1-a),(rg[t,z],1-b)];rhs=HOT_MAX-(1-a)*ambient[t]
                    if t:terms.extend([(oil[t-1,z],a),(grad[t-1,z],b)])
                    else:rhs-=a*init[z,0]+b*init[z,1]
                    lp.row(terms,rhs)
    x=lp.solve();return {n:x[i] for n,i in [('p',p),('k',k),('shed',shed),('flex',flex),('missed',missed),('ch',ch),('dis',dis),('soc',soc),('oil',oil),('grad',grad)]}

def replay(s,policy):
    state=initial(s.ambient[0]);plan_state=state.copy();soc0=np.full(2,4. if policy.storage else 0.);rows=[];days=[]
    for day in range(3):
        sl=slice(day*24,(day+1)*24)
        try:d=dispatch_day(s.ambient[sl],s.demand[sl],s.available[sl],s.tie[sl],plan_state,soc0,policy)
        except RuntimeError as e:raise RuntimeError(f'scenario {s.id} {policy.name} day {day}: {e}') from e
        prev=np.vstack([soc0,d['soc'][:-1]])
        days.append(dict(scenario=s.id,policy=policy.name,day=day,flex_ens_mwh=d['missed'].sum(),soc_error=np.max(abs(d['soc']-prev-ETA*d['ch']+d['dis']/ETA)),terminal_soc_error=np.max(abs(d['soc'][-1]-soc0)),task_error=np.max(abs(d['flex'].sum(0)+d['missed']-5)),simultaneous=np.minimum(d['ch'],d['dis']).max(),load_balance_error=np.max(abs(d['p']+d['shed']-s.demand[sl]-d['flex']-d['ch']+d['dis']))))
        for t in range(24):
            h=24*day+t;av=s.available[h];tie=s.tie[h];p=d['p'][t];r=power_flow(p,av,bool(tie));cert=cert_bounds(p,av,tie,policy.radius);cur=r['currents'];pk=[];op=[]
            for z in range(2):
                o,g=steady_rises(cur[z]);o,g=(o,g) if av[z] else (0.,0.);eq=np.array([s.ambient[h]+o*s.oil_scale[z],g*s.winding_scale[z]])
                tr=eq+(state[z]-eq)*np.exp(-np.arange(61)[:,None]*BASE.rates()[:2]);state[z]=tr[-1];pk.append(tr.sum(1).max());op.append(tr[:,0].max())
            vv=r['voltages'];conn=r['connected'];cap=K_MAX if policy.dynamic else 1.
            rows.append(dict(scenario=s.id,weather=s.weather,event=s.event,policy=policy.name,hour=h,ens_mwh=d['shed'][t].sum(),flex_served_mwh=d['flex'][t].sum(),battery_discharge_mwh=d['dis'][t].sum(),p_A=p[0],p_B=p[1],v_A=vv[0],v_B=vv[1],k_A=cur[0],k_B=cur[1],tie_current=cur[2],loss_mw=r['loss_mw'],slack_mw=r['slack_mw'],max_hot_C=max(pk),max_oil_C=max(op),planned_hot_end=(d['oil'][t]+d['grad'][t]).max(),converged=r['ok'],electrical_violation=not r['ok'] or np.any((vv<VMIN-1e-7)|(vv>VMAX+1e-7)) or np.any(cur[:2]>cap+1e-7) or cur[2]>TIE_I_MAX+1e-7,thermal_violation=max(pk)>HOT_MAX+1e-7 or max(op)>OIL_MAX+1e-7,certificate_current_error=np.max(cur[:2]-d['k'][t]),certificate_voltage_error=np.max(cert['voltage_lower'][conn]-vv[conn],initial=-1.),certificate_tie_error=cur[2]-cert['tie_upper'],certificate_disk_error=np.max(cert['disk']-policy.radius*(1-policy.radius)),power_balance_error=r['power_balance_error_mw'],residual_pu=r['residual_pu'],island_service_mwh=(s.demand[h]-d['shed'][t]+d['flex'][t])[~conn].sum()))
        # Propagate planning envelope rather than observing hidden heating factors.
        plan_state=np.column_stack([d['oil'][-1],d['grad'][-1]]);soc0=d['soc'][-1].copy()
    return pd.DataFrame(rows),pd.DataFrame(days)

def checkpoint_paths(out,i):
    return out/f'checkpoint_{i:02d}_h.csv',out/f'checkpoint_{i:02d}_d.csv'

def run_checkpoint(item):
    s,out=item;hs=[];ds=[]
    for p in POLICIES:
        h,d=replay(s,p);hs.append(h);ds.append(d)
    hp,dp=checkpoint_paths(out,s.id);pd.concat(hs).to_csv(hp,index=False);pd.concat(ds).to_csv(dp,index=False)
    return s.id

def main():
    import json
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path('results/v061');out.mkdir(parents=True,exist_ok=True);hs=[];ds=[]
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=1);ap.add_argument('--resume',action='store_true',help='reuse checkpoints from the identical code and inputs only');args=ap.parse_args()
    cases=list(scenarios());pending=[]
    for s in cases:
        hp,dp=checkpoint_paths(out,s.id)
        if not args.resume or not hp.exists() or not dp.exists():pending.append((s,out))
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i in pool.map(run_checkpoint,pending):print('saved',i,flush=True)
    else:
        for item in pending:print('saved',run_checkpoint(item),flush=True)
    for s in cases:
        hp,dp=checkpoint_paths(out,s.id);hs.append(pd.read_csv(hp));ds.append(pd.read_csv(dp));print(s.id,flush=True)
    h=pd.concat(hs,ignore_index=True);d=pd.concat(ds,ignore_index=True)
    a=h.groupby(['scenario','weather','event','policy']).agg(base_ens_mwh=('ens_mwh','sum'),thermal_hours=('thermal_violation','sum'),electrical_hours=('electrical_violation','sum'),peak_hot_C=('max_hot_C','max'),peak_oil_C=('max_oil_C','max'),loss_mwh=('loss_mw','sum'),battery_discharge_mwh=('battery_discharge_mwh','sum')).reset_index().merge(d.groupby(['scenario','policy']).flex_ens_mwh.sum().reset_index());a['ens_mwh']=a.base_ens_mwh+a.flex_ens_mwh;a['thermal_case']=a.thermal_hours>0;a['electrical_case']=a.electrical_hours>0
    summary=a.groupby('policy').agg(mean_ens_mwh=('ens_mwh','mean'),mean_base_ens_mwh=('base_ens_mwh','mean'),mean_flex_ens_mwh=('flex_ens_mwh','mean'),thermal_hours=('thermal_hours','sum'),electrical_hours=('electrical_hours','sum'),thermal_cases=('thermal_case','sum'),electrical_cases=('electrical_case','sum'),max_hot_C=('peak_hot_C','max'),mean_loss_mwh=('loss_mwh','mean')).reset_index()
    old=pd.read_csv('results/v060/scenario_metrics.csv');old=old[old.policy=='thermal_envelope_flex'][['scenario','ens_mwh']].rename(columns={'ens_mwh':'transport_ens_mwh'});paired=a[a.policy=='ac_envelope_flex'].merge(old);paired['restriction_cost_mwh']=paired.ens_mwh-paired.transport_ens_mwh
    for n,obj in [('hourly',h),('daily_audit',d),('scenario_metrics',a),('summary',summary),('transport_comparison',paired)]:obj.to_csv(out/f'{n}.csv',index=False,float_format='%.10g')
    audit={k:float(h[k].max()) for k in ['certificate_current_error','certificate_voltage_error','certificate_tie_error','certificate_disk_error','power_balance_error','residual_pu','island_service_mwh']};audit.update({k:float(d[k].max()) for k in ['soc_error','terminal_soc_error','task_error','simultaneous','load_balance_error']});audit.update(ac_hours=len(h),lp_solves=len(d),pandapower_executed=False);(out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    fig,ax=plt.subplots(figsize=(9,5));q=summary.sort_values('mean_ens_mwh');ax.barh(q.policy,q.mean_ens_mwh);ax.set(xlabel='Mean ENS per 72 h synthetic scenario (MWh)',title='AC-restricted electrothermal dispatch');fig.tight_layout();fig.savefig(out/'ens.png',dpi=160);plt.close(fig)
    print(summary.to_string(index=False));print(audit)
    assert not h.electrical_violation.any() and not h[~h.policy.eq('ac_thermal_nominal')].thermal_violation.any()

if __name__=='__main__':main()
