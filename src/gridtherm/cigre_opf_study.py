"""Static and chronological comparison of fixed, adaptive and nonlinear dispatch."""
from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import time
import numpy as np
import pandas as pd
from .cigre_mv import DEMAND,Topology,circuit,dispatch,check,solve
from .cigre_study import TOPOLOGIES,RADIUS,thermal_step,cap
from .cigre_opf import adaptive,nonlinear,center,centered_bounds,centered_step
from .cigre_horizon import optimise,replay_plan
from .network_dispatch import steady_rises,HOT_MAX,OIL_MAX

def static_cases():
    rows=[];rng=np.random.default_rng(6606)
    for name,top in TOPOLOGIES.items():
        for j in range(8):
            factor=(.65,.85,1.,1.15)[j%4];d=DEMAND*factor if j<4 else DEMAND*factor*rng.uniform(.8,1.2,14)
            c=circuit(top);st=time.perf_counter();f,_=dispatch(d,top,RADIUS);ta=time.perf_counter();g,m=adaptive(d,top);tb=time.perf_counter();h,k=nonlinear(d,top,start=g);tc=time.perf_counter()
            for x in (f,g,h):assert not check(d*x,top)[1]
            rows.append(dict(topology=name,case=j,factor=factor,requested=d.real.sum(),connected_upper=d.real[c.ids-1].sum(),fixed=d.real@f,adaptive=d.real@g,nonlinear=d.real@h,fixed_seconds=ta-st,adaptive_seconds=tb-ta,nonlinear_increment_seconds=tc-tb,**m,nlp_success=k['success'],nlp_accepted=k['accepted'],nlp_iterations=k['nit'],nlp_message=k['message']))
    return pd.DataFrame(rows)

def random_audit(n=24,seed=6607):
    rng=np.random.default_rng(seed);rows=[]
    for name,top in TOPOLOGIES.items():
        c=circuit(top)
        if not len(c.ids):continue
        for j in range(n):
            d=DEMAND*rng.uniform(.5,1.5,14);f,_=dispatch(d,top,RADIUS);f*=rng.uniform(.5,.99)
            z=center(d,top,f);rad=(.008,.025,.065)[j%3];g,e,ok=centered_step(d,top,f,rad,z=z)
            if not ok:rows.append(dict(topology=name,case=j,radius=rad,accepted=False,failed=False));continue
            A,b=centered_bounds(z,rad,c.limit);idx=c.ids-1;x=g[idx]-f[idx];vec=np.r_[x,abs(x)];v0=bool(np.max(-b,initial=0)<1e-8)
            for a in ((1.,.25,.5,.75) if v0 else (1.,)):
                h=f.copy();h[idx]+=a*x;ref=solve(d*h,top);other=solve(d*h,top,'fixed');disk=max(abs(ref['v'][c.ids]/z.v-1),default=0.)
                residual=max(A@(a*vec)-b,default=0.);bad=check(d*h,top)[1] or disk>rad+1e-7 or residual>1e-7
                rows.append(dict(topology=name,case=j,radius=rad,accepted=True,segment=a,certificate_residual=residual,disk=disk,voltage_error=max(abs(ref['v']-other['v'])),current_error=max(abs(ref['current']-other['current'])),failed=bad))
    return pd.DataFrame(rows)

def inputs(weather,event):
    a0={'cold':-5.,'mild':18.,'hot':34.}[weather];ambient=[];d=[];tops=[]
    for t in range(48):
        h=t%24;ambient.append(a0+3*np.cos(2*np.pi*(h-15)/24));factor=.63+.30*np.exp(-((h-8)/3)**2)+.55*np.exp(-((h-18)/4)**2);d.append(DEMAND*factor)
        av=(True,True);ties=(False,False,False);failed=()
        if 28<=t<36:
            if event=='T1':av=(False,True)
            if event=='T2':av=(True,False)
            if event=='line':failed=(1,)
            if event!='none':ties=(False,False,True)
        tops.append(Topology(av,ties,failed))
    o,g=steady_rises(.55);return np.array(d),tops,np.array(ambient),np.tile([a0+1.08*o,1.10*g],(2,1))

def guarded_cap(state,ambient,available):
    # Interior numerical guard against solver current error propagating to
    # a state a few microkelvin above the physical threshold.
    k=cap(state,ambient,available,True)
    return max(0.,k-2e-6) if 0<k<1.3 else k

def replay(arg):
    weather,event,policy=arg;d,tops,a,state=inputs(weather,event);rows=[]
    def record(t,r,o,h,f,k,seconds,steps,seed=np.nan,nlp_success=True,nlp_accepted=True):
        c=circuit(tops[t]);rows.append(dict(weather=weather,event=event,policy=policy,hour=t,ambient=a[t],requested_mw=d[t].real.sum(),served_mw=d[t].real@f,ens_mwh=d[t].real@(1-f),min_v=min(r['vm'][c.ids],default=np.nan),max_line_loading=max(r['current'][4:]/c.limit[4:]),max_trafo_current=max(r['current'][:4]),peak_oil=o,peak_hot=h,electrical_violation=not r['ok'] or np.any(r['vm'][c.ids]<.95-1e-7) or np.any(r['vm'][c.ids]>1.05+1e-7) or np.any(r['current']>np.r_[np.repeat(k,2),c.limit[4:]]+1e-7),thermal_violation=o>OIL_MAX+1e-7 or h>HOT_MAX+1e-7,seconds=seconds,steps=steps,seed_served=seed,nlp_success=nlp_success,nlp_accepted=nlp_accepted,**{f'fraction_{i+1}':float(x) for i,x in enumerate(f)},cap1=k[0],cap2=k[1]))
    if policy=='block6':
        for t in range(0,48,6):
            start=time.perf_counter();f,k,m=optimise(d[t:t+6],tops[t:t+6],a[t:t+6],state);state,rr=replay_plan(d[t:t+6],tops[t:t+6],a[t:t+6],state,f,k);dt=time.perf_counter()-start
            for j,(r,o,h) in enumerate(rr):record(t+j,r,o,h,f[j],k[j],dt if j==0 else 0.,m['accepted'] if j==0 else 0,m['seed_served'] if j==0 else np.nan)
    else:
        for t,top in enumerate(tops):
            st=time.perf_counter();c=circuit(top);k=np.array([guarded_cap(state[i],a[t],av) for i,av in enumerate(top.transformers)]);lim=c.limit.copy();lim[:4]=np.repeat(k,2);f,m=adaptive(d[t],top,lim);nlp=dict(success=True,accepted=True)
            if policy=='nonlinear':f,nlp=nonlinear(d[t],top,lim,f)
            r,bad=check(d[t]*f,top,lim);assert not bad;o=[];h=[]
            for i,av in enumerate(top.transformers):
                state[i],x,y=thermal_step(state[i],max(r['current'][2*i:2*i+2]),a[t],av);o.append(x);h.append(y)
            record(t,r,max(o),max(h),f,k,time.perf_counter()-st,m['steps'],nlp_success=nlp['success'],nlp_accepted=nlp['accepted'])
    return rows

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--resume',action='store_true');args=p.parse_args();out=Path('results/v066');out.mkdir(parents=True,exist_ok=True);parts=out/'parts';parts.mkdir(exist_ok=True)
    for name,fn in [('static_cases',static_cases),('centered_audit',random_audit)]:
        if not args.resume or not (out/f'{name}.csv').exists():
            df=fn();df.to_csv(out/f'{name}.csv',index=False);print(name,len(df),flush=True)
    aud=pd.read_csv(out/'centered_audit.csv');assert not aud.failed.any()
    jobs=list(product(('cold','mild','hot'),('none','T1','T2','line'),('adaptive','nonlinear','block6')))
    todo=[j for j in jobs if not args.resume or not (parts/('_'.join(j)+'.csv')).exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for j,rows in zip(todo,pool.map(replay,todo)):
            pd.DataFrame(rows).to_csv(parts/('_'.join(j)+'.csv'),index=False);print('Completed',j,flush=True)
    h=pd.concat([pd.read_csv(parts/('_'.join(j)+'.csv')) for j in jobs],ignore_index=True);h.to_csv(out/'hourly.csv',index=False);assert not h.electrical_violation.any() and not h.thermal_violation.any()
    m=h.groupby(['weather','event','policy']).agg(ens_mwh=('ens_mwh','sum'),peak_hot=('peak_hot','max'),peak_oil=('peak_oil','max'),seconds=('seconds','sum'),steps=('steps','sum'),nlp_success=('nlp_success','sum'),nlp_accepted=('nlp_accepted','sum')).reset_index();prev=pd.read_csv('results/v065/scenario_metrics.csv');prev=prev[prev.policy=='thermal_restore'][['weather','event','policy','ens_mwh','peak_hot','peak_oil']];prev=prev.assign(policy='fixed_v065');m=pd.concat([m,prev],ignore_index=True);m.to_csv(out/'scenario_metrics.csv',index=False);s=m.groupby('policy').agg(mean_ens_mwh=('ens_mwh','mean'),peak_hot=('peak_hot','max'),peak_oil=('peak_oil','max'),seconds=('seconds','sum')).reset_index();s.to_csv(out/'summary.csv',index=False);print(s.to_string(index=False),flush=True)
    pivot=m.pivot(index=['weather','event'],columns='policy',values='ens_mwh');pivot.to_csv(out/'paired.csv');print(pivot.to_string(),flush=True)
if __name__=='__main__':main()
