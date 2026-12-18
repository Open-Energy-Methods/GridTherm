"""Research-only P/Q AC restriction and causal rolling dispatch of synthetic network.
Nonnegative net P/Q, no island supply or export. No grid-forming claim.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import root,linprog
from .ac_dispatch import circuit
from .network_ac_screen import VMIN,VMAX,TIE_I_MAX,ZT,ZTIE
from .network_dispatch import LP,BASE,KNOTS,secants,steady_rises,initial,scenarios,RATED_MVA,PF,K_MAX,BPOWER,BENERGY,ETA,HOT_MAX,OIL_MAX
TAN=np.tan(np.arccos(PF)); INV=3.; SIDES=16; R=.10

@dataclass(frozen=True)
class Policy:
    name:str
    reactive:bool=True
    dynamic:bool=True
    perfect:bool=False
    reserve:bool=False
    tight:bool=False
POLICIES=(Policy('perfect_PQ',perfect=True),Policy('rolling_PQ'),Policy('rolling_P_only',reactive=False),Policy('rolling_static_PQ',dynamic=False),Policy('rolling_reserve_PQ',reserve=True),Policy('perfect_tight_PQ',perfect=True,tight=True),Policy('rolling_tight_PQ',tight=True),Policy('rolling_tight_P_only',reactive=False,tight=True),Policy('rolling_tight_static_PQ',dynamic=False,tight=True))

@lru_cache(None)
def pq_coeff(a,b,tie,r=R):
    con,Z,H=circuit(a,b,tie)
    # w=[P_A,P_B,Q_A,Q_B] in MW/Mvar; conjugated demand per unit.
    Zc=np.c_[Z,-1j*Z]/RATED_MVA; Hc=np.c_[H,-1j*H]/RATED_MVA
    A=abs(Zc); D=Zc.real; E=A*r/(1-r)
    # Re(v) >= 1-(D+E)w; Re(v) <= 1+(-D+E)w, |Im(v)|<=r.
    lower=D+E; upper=-D+E
    # Tight branch bound: projection polygon for nominal complex current plus
    # triangle bound on nonlinear deviation. Max projection / cos(pi/m) >= |I_nom|.
    angles=2*np.pi*np.arange(SIDES)/SIDES
    planes=np.array([np.real(Hc*np.exp(-1j*theta))/np.cos(np.pi/SIDES)+abs(Hc)*r/VMIN for theta in angles]).transpose(1,0,2)
    # Also simple triangle; use projection bound for tie, triangle for transformers.
    return con,A,lower,upper,abs(Hc)/VMIN,planes

def pq_flow(p,q,av,tie):
    p=np.asarray(p);q=np.asarray(q);con,Z,H=circuit(bool(av[0]),bool(av[1]),bool(tie));idx=np.flatnonzero(con)
    s=(p+1j*q)/RATED_MVA
    v=np.ones(2,complex)
    if len(idx):
        z=Z[np.ix_(idx,idx)];ss=s[idx]
        def f(x):
            w=x[:len(idx)]+1j*x[len(idx):];e=w-1+z@np.conj(ss/w);return np.r_[e.real,e.imag]
        sol=root(f,np.r_[np.ones(len(idx)),np.zeros(len(idx))],tol=1e-10);v[idx]=sol.x[:len(idx)]+1j*sol.x[len(idx):];res=max(abs(f(sol.x)),default=0.)
    else:res=0.
    i=H@np.conj(s/v);cur=abs(i)
    loss=RATED_MVA*np.dot(cur**2,[ZT.real,ZT.real,ZTIE.real]);qloss=RATED_MVA*np.dot(cur**2,[ZT.imag,ZT.imag,ZTIE.imag]);slack=RATED_MVA*np.conj(i[:2].sum())
    ok=res<1e-8 and np.all(abs(v[idx])>.5) and max(abs(s[~con]),default=0.)<1e-8
    return dict(con=con,v=np.where(con,abs(v),np.nan),k=cur,ok=ok,res=res,loss=loss,balance=abs(slack-(p+1j*q).sum()-loss-1j*qloss))

def forecast(s,h,end,reserve=False):
    """No future actual inputs: observed current hour, prior-day analogue or declared climatology."""
    ts=np.arange(h,end);hod=ts%24
    a0={'cold':-3.,'mild':18.,'hot':34.}[s.weather]+4*np.cos(2*np.pi*(hod-15)/24)
    b=5.1+2.1*np.exp(-((hod-8)/2.8)**2)+4.3*np.exp(-((hod-18)/3.7)**2)+{'cold':1.4,'mild':0.,'hot':1.0}[s.weather]
    d0=np.column_stack([b,b*.86+.6]);a=a0.copy();d=d0.copy()
    if h>=24:
        a=s.ambient[ts-24].copy();d=s.demand[ts-24].copy()
    # Decaying current innovation; persistence of current topology, no outage oracle.
    decay=np.exp(-(ts-h)/6.);a+=(s.ambient[h]-a[0])*decay;d+=(s.demand[h]-d[0])*decay[:,None]
    if reserve:a[1:]+=2.;d[1:]*=1.05
    a[0]=s.ambient[h];d[0]=s.demand[h]
    return a,np.maximum(d,0.),np.tile(s.available[h],(len(ts),1)),np.full(len(ts),s.tie[h],bool)

def plan(ambient,demand,av,tie,init,soc0,remaining,hour0,policy):
    N=len(ambient);shape=(N,2);lp=LP();hours=np.arange(hour0,hour0+N)%24
    connected=np.array([circuit(bool(a),bool(b),bool(t))[0] for (a,b),t in zip(av,tie)])
    p=lp.var(shape,hi=30.*connected,cost=1e-5);q=lp.var(shape,hi=15.*connected,cost=1e-6);k=lp.var(shape,hi=(K_MAX if policy.dynamic else 1.)*av,cost=1e-6)
    shed=lp.var(shape,lo=np.where(connected,0.,demand),hi=demand,cost=1.);flex=lp.var(shape,hi=((hours>=8)&(hours<22))[:,None]*connected*2.);miss=lp.var((2,),hi=remaining,cost=1.)
    ch=lp.var(shape,hi=BPOWER*connected,cost=.001);dis=lp.var(shape,hi=BPOWER*connected,cost=.001);qr=lp.var(shape,hi=INV*connected if policy.reactive else 0.,cost=.0001)
    soc=lp.var(shape,hi=BENERGY);short=lp.var((2,),hi=4.,cost=2.);surplus=lp.var((2,),hi=4.,cost=.05)
    mva=lp.var(shape,hi=45.*connected,cost=1e-7) if policy.tight else None
    ro=lp.var(shape,cost=1e-7);rg=lp.var(shape,cost=1e-7);oil=lp.var(shape,lo=-100.,hi=OIL_MAX);grad=lp.var(shape,hi=150.)
    ao,ag=np.exp(-60*BASE.rates()[:2]);mo,bo=secants(steady_rises(KNOTS)[0]*1.08);mg,bg=secants(steady_rises(KNOTS)[1]*1.10)
    for t in range(N):
        con,A,L,U,C,T=pq_coeff(bool(av[t,0]),bool(av[t,1]),bool(tie[t]));w=np.r_[p[t],q[t]]
        if not policy.tight:
            for z in range(2):
                if con[z]:
                    for row,rhs in [(A[z],R*(1-R)),(L[z],1-VMIN),(U[z],np.sqrt(VMAX**2-R**2)-1)]:lp.row(list(zip(w,row)),rhs)
                lp.row(list(zip(w,C[z]))+[(k[t,z],-1.)],0.)
            for row in T[2]:lp.row(list(zip(w,row)),TIE_I_MAX)
        else:
            # Group P and Q of each load before taking the triangle bound.
            # Polygon circumscribes apparent-power norm; for P,Q>=0 it is
            # no larger than P+Q, so the same certificate is less conservative.
            Zabs=A[:,:2]; Habs=C[:,:2]*VMIN; D=L-A*R/(1-R)
            for z in range(2):
                for th in (np.arange(4)+.5)*np.pi/8:
                    lp.row([(p[t,z],np.cos(th)/np.cos(np.pi/16)),(q[t,z],np.sin(th)/np.cos(np.pi/16)),(mva[t,z],-1.)],0.)
                if con[z]:
                    lp.row(list(zip(mva[t],Zabs[z])),R*(1-R))
                    err=list(zip(mva[t],Zabs[z]*R/(1-R)))
                    lp.row(list(zip(w,D[z]))+err,1-VMIN)
                    lp.row(list(zip(w,-D[z]))+err,np.sqrt(VMAX**2-R**2)-1)
                lp.row(list(zip(mva[t],Habs[z]/VMIN))+[(k[t,z],-1.)],0.)
            err=Habs[2]*R/VMIN
            for row in T[2]:
                lp.row(list(zip(w,row-np.r_[err,err]))+list(zip(mva[t],err)),TIE_I_MAX)
    for z in range(2):
        lp.row([(flex[t,z],1.) for t in range(N)]+[(miss[z],1.)],remaining[z],True)
        lp.row([(soc[-1,z],1.),(short[z],1.),(surplus[z],-1.)],4.,True)
        for t in range(N):
            lp.row([(p[t,z],1.),(shed[t,z],1.),(flex[t,z],-1.),(ch[t,z],-1.),(dis[t,z],1.)],demand[t,z],True)
            lp.row([(q[t,z],1.),(qr[t,z],1.),(shed[t,z],TAN),(flex[t,z],-TAN)],TAN*demand[t,z],True)
            # Conservative polygon on (charge+discharge,Q_support), inside 3 MVA circle.
            for th in (np.arange(SIDES)+.5)*2*np.pi/SIDES:
                if np.cos(th)>0 and np.sin(th)>0:lp.row([(ch[t,z],np.cos(th)),(dis[t,z],np.cos(th)),(qr[t,z],np.sin(th))],INV*np.cos(np.pi/SIDES))
            terms=[(soc[t,z],1.),(ch[t,z],-ETA),(dis[t,z],1/ETA)]
            if t:terms.append((soc[t-1,z],-1.))
            lp.row(terms,0. if t else soc0[z],True)
            for ind,m,b in [(ro,mo,bo),(rg,mg,bg)]:
                if av[t,z]:
                    for mm,bb in zip(m,b):lp.row([(k[t,z],mm),(ind[t,z],-1.)],-bb)
                else:lp.row([(ind[t,z],1.)],0.,True)
            for x,rr,a,offset,ini in [(oil,ro,ao,ambient[t],init[z,0]),(grad,rg,ag,0.,init[z,1])]:
                terms=[(x[t,z],1.),(rr[t,z],-(1-a))]
                if t:terms.append((x[t-1,z],-a))
                lp.row(terms,(1-a)*offset+(0. if t else a*ini),True)
            # Bound sum of monotone states by all endpoint combinations of quarter intervals.
            for left,right in zip((0.,.25,.5,.75),(.25,.5,.75,1.)):
                for u,v in [(left,left),(left,right),(right,left),(right,right)]:
                    a,b=ao**u,ag**v;terms=[(ro[t,z],1-a),(rg[t,z],1-b)];rhs=HOT_MAX-(1-a)*ambient[t]
                    if t:terms.extend([(oil[t-1,z],a),(grad[t-1,z],b)])
                    else:rhs-=a*init[z,0]+b*init[z,1]
                    lp.row(terms,rhs)
    try:
        x=lp.solve()
    except RuntimeError as first:
        # HiGHS simplex can return Unknown on degenerate late-day plans.
        # Retry the identical LP, not a relaxed physical problem.
        A,b=lp.matrix(lp.eq);U,v=lp.matrix(lp.ub);x=None
        for method,options in [('highs-ipm',{}),('highs-ds',{'presolve':False})]:
            res=linprog(lp.c,A_ub=U,b_ub=v,A_eq=A,b_eq=b,bounds=lp.bounds,method=method,options=options)
            if res.success:
                z=res.x;lo,hi=np.asarray(lp.bounds,dtype=float).T
                violation=max(np.max(abs(A@z-b),initial=0.),np.max(U@z-v,initial=0.),np.nanmax(lo-z),np.nanmax(z-hi))
                if violation<=1e-6:
                    import warnings
                    warnings.warn(f'Identical LP solver fallback {policy.name} hour {hour0}: {method}; residual {violation:.3g}',RuntimeWarning)
                    x=z;break
        if x is None:raise RuntimeError(f'{policy.name} hour {hour0}: unchanged LP solver retry failed: {first}') from first
    return {n:x[i] for n,i in [('p',p),('q',q),('k',k),('shed',shed),('flex',flex),('ch',ch),('dis',dis),('qr',qr),('soc',soc),('oil',oil),('grad',grad),('miss',miss),('short',short)]}

def replay(s,policy):
    state=initial(s.ambient[0]);bound=state.copy();soc=np.full(2,4.);rows=[];days=[];solves=0
    for day in range(3):
        rem=np.full(2,5.);start=day*24;end=start+24;start_soc=soc.copy()
        if policy.perfect:
            sl=slice(start,end);d=plan(s.ambient[sl],s.demand[sl],s.available[sl],s.tie[sl],bound,soc,rem,start,policy);solves+=1
        for h in range(start,end):
            if not policy.perfect:
                a,dem,av,tie=forecast(s,h,end,policy.reserve);d=plan(a,dem,av,tie,bound,soc,rem,h,policy);solves+=1;idx=0
            else:idx=h-start
            x={n:d[n][idx] for n in ('p','q','k','shed','flex','ch','dis','qr','soc','oil','grad')}
            r=pq_flow(x['p'],x['q'],s.available[h],s.tie[h]);pk=[];op=[]
            for z in range(2):
                o,g=steady_rises(r['k'][z]);o,g=(o,g) if s.available[h,z] else (0.,0.);eq=np.array([s.ambient[h]+o*s.oil_scale[z],g*s.winding_scale[z]])
                tr=eq+(state[z]-eq)*np.exp(-np.arange(61)[:,None]*BASE.rates()[:2]);state[z]=tr[-1];pk.append(tr.sum(1).max());op.append(tr[:,0].max())
            inv=np.hypot(x['ch']+x['dis'],x['qr']);cap=K_MAX if policy.dynamic else 1.;vv=r['v'];con=r['con'];soc_error=max(abs(x['soc']-soc-ETA*x['ch']+x['dis']/ETA));rem=np.maximum(0.,rem-x['flex']);soc=x['soc'].copy();bound=np.column_stack([x['oil'],x['grad']]);
            rows.append(dict(scenario=s.id,weather=s.weather,event=s.event,policy=policy.name,hour=h,ens_mwh=x['shed'].sum(),flex_mwh=x['flex'].sum(),charge_mwh=x['ch'].sum(),discharge_mwh=x['dis'].sum(),q_support_mvar=x['qr'].sum(),loss_mwh=r['loss'],min_voltage=np.min(vv[con],initial=1.),max_current=max(r['k'][:2]),tie_current=r['k'][2],max_hot_C=max(pk),max_oil_C=max(op),max_inverter_MVA=max(inv),electrical_violation=not r['ok'] or np.any((vv<VMIN-1e-7)|(vv>VMAX+1e-7)) or max(r['k'][:2])>cap+1e-7 or r['k'][2]>TIE_I_MAX+1e-7 or max(inv)>INV+1e-7,thermal_violation=max(pk)>HOT_MAX+1e-7 or max(op)>OIL_MAX+1e-7,ac_residual=r['res'],ac_balance=r['balance'],soc_error=soc_error,simultaneous=max(np.minimum(x['ch'],x['dis'])),p_balance=max(abs(x['p']+x['shed']-s.demand[h]-x['flex']-x['ch']+x['dis'])),q_balance=max(abs(x['q']+x['qr']-TAN*(s.demand[h]-x['shed']+x['flex']))),thermal_bound_error=np.max(state-bound),current_bound_error=max(r['k'][:2]-x['k']),island_service=(s.demand[h]-x['shed']+x['flex'])[~con].sum(),forecast_next24_mae=(np.mean(abs(dem[1:]-s.demand[h+1:end])) if not policy.perfect and h+1<end else np.nan)))
        days.append(dict(scenario=s.id,policy=policy.name,day=day,flex_missed=rem.sum(),soc_start=start_soc.sum(),soc_end=soc.sum(),soc_short=np.maximum(4-soc,0).sum(),soc_surplus=np.maximum(soc-4,0).sum(),solves=solves))
    return pd.DataFrame(rows),pd.DataFrame(days)

def one(item):
    s,out,resume=item;hp=out/f'case_{s.id:02d}_hour.csv';dp=out/f'case_{s.id:02d}_day.csv';hs=[];ds=[];complete=set()
    if resume and hp.exists() and dp.exists():
        oldh=pd.read_csv(hp);oldd=pd.read_csv(dp);complete=set(oldh.policy)&set(oldd.policy);hs.append(oldh[oldh.policy.isin(complete)]);ds.append(oldd[oldd.policy.isin(complete)])
    for p in POLICIES:
        if p.name not in complete:
            h,d=replay(s,p);hs.append(h);ds.append(d)
    pd.concat(hs).to_csv(hp.with_suffix('.tmp'),index=False);pd.concat(ds).to_csv(dp.with_suffix('.tmp'),index=False);hp.with_suffix('.tmp').replace(hp);dp.with_suffix('.tmp').replace(dp);return s.id

def main():
    import argparse,json
    from concurrent.futures import ProcessPoolExecutor
    ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=36);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--resume',action='store_true',help='reuse checkpoints only with identical code and scenario inputs');args=ap.parse_args();out=Path('results/v062');out.mkdir(parents=True,exist_ok=True);cases=list(scenarios(args.n));pending=[(s,out,args.resume) for s in cases if not args.resume or not (out/f'case_{s.id:02d}_hour.csv').exists() or not (out/f'case_{s.id:02d}_day.csv').exists() or set(pd.read_csv(out/f'case_{s.id:02d}_day.csv').policy)!=set(p.name for p in POLICIES)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i in pool.map(one,pending):print('saved',i,flush=True)
    h=pd.concat([pd.read_csv(out/f'case_{s.id:02d}_hour.csv') for s in cases],ignore_index=True);d=pd.concat([pd.read_csv(out/f'case_{s.id:02d}_day.csv') for s in cases],ignore_index=True)
    a=h.groupby(['scenario','weather','event','policy']).agg(base_ens=('ens_mwh','sum'),q_support=('q_support_mvar','sum'),electrical_hours=('electrical_violation','sum'),thermal_hours=('thermal_violation','sum'),max_hot=('max_hot_C','max'),loss_mwh=('loss_mwh','sum'),forecast_mae=('forecast_next24_mae','mean')).reset_index().merge(d.groupby(['scenario','policy']).agg(flex_missed=('flex_missed','sum'),soc_short=('soc_short','sum'),final_soc=('soc_end','last'),solves=('solves','last')).reset_index());a['ens_mwh']=a.base_ens+a.flex_missed
    # Explicit inventory correction: not energy unserved; augmented objective adds SOC shortfall penalty per day.
    a['augmented_loss']=a.ens_mwh+2*a.soc_short
    summary=a.groupby('policy').agg(cases=('scenario','size'),mean_ens=('ens_mwh','mean'),mean_base_ens=('base_ens','mean'),mean_flex_missed=('flex_missed','mean'),mean_augmented_loss=('augmented_loss','mean'),mean_soc_short=('soc_short','mean'),mean_final_soc=('final_soc','mean'),mean_q_support=('q_support','mean'),mean_loss_mwh=('loss_mwh','mean'),max_hot=('max_hot','max'),electrical_hours=('electrical_hours','sum'),thermal_hours=('thermal_hours','sum'),mean_forecast_mae=('forecast_mae','mean'),solves=('solves','sum')).reset_index()
    for n,obj in [('hourly',h),('daily',d),('scenario_metrics',a),('summary',summary)]:obj.to_csv(out/f'{n}.csv',index=False,float_format='%.10g')
    audit={k:float(h[k].max()) for k in ['ac_residual','ac_balance','soc_error','p_balance','q_balance','thermal_bound_error','current_bound_error','simultaneous','island_service','max_inverter_MVA']};audit.update(hours=len(h),solves=int(a.solves.sum()),electrical_hours=int(h.electrical_violation.sum()),thermal_hours=int(h.thermal_violation.sum()));(out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(summary.to_string(index=False));print(audit)
if __name__=='__main__':main()
