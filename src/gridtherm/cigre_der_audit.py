"""Signed-injection certificate stress and saved schedule replay."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from .cigre_der import *
from .cigre_study import TOPOLOGIES
from .cigre_mv import dispatch

def signed_audit(n=16,seed=6710):
    rng=np.random.default_rng(seed);rows=[]
    for name,top in TOPOLOGIES.items():
        c=circuit(top);idx=c.ids-1
        if not len(idx):
            z=np.zeros(14,complex);r,bad=check(z,top);rows.append(dict(topology=name,case=0,kind='blackout',failed=bad,reverse_slack=False,voltage_error=0.,current_error=0.,certificate_residual=0.,disk=0.));continue
        f,_=dispatch(DEMAND,top);base=DEMAND*f*.55
        for j in range(n):
            anchor=np.zeros(14,complex) if j%2==0 else base;rad=.12 if j%2==0 else .025;A,b,K=signed_bounds(top,anchor,rad);b=b-K@np.array(top.transformers,dtype=float)
            delta=rng.normal(0,1,len(idx))+1j*rng.normal(0,1,len(idx))
            if j%4==0:delta=-abs(delta.real)+1j*delta.imag
            vec=np.r_[delta.real,delta.imag];vec=np.r_[vec,abs(vec)];av=A@vec
            upper=min(b[av>1e-12]/av[av>1e-12],default=1.)
            if min(b)<-1e-8 or upper<0:raise RuntimeError('invalid audit anchor')
            scale=upper*(.999999 if j%2==0 else rng.uniform(.15,.95));s=anchor.copy();s[idx]+=delta*scale
            r,bad=check(s,top);other=solve(s,top,'fixed');disk=max(abs(r['v'][c.ids]/solve(anchor,top)['v'][c.ids]-1));res=max(A@(vec*scale)-b,default=0.)
            rows.append(dict(topology=name,case=j,kind='zero_center' if j%2==0 else 'loaded_center',failed=bad or not other['ok'] or disk>rad+1e-7 or res>1e-7,reverse_slack=r['slack'].real< -1e-7,voltage_error=max(abs(r['v']-other['v'])),current_error=max(abs(r['current']-other['current'])),certificate_residual=res,disk=disk))
    return pd.DataFrame(rows)

def stress_export():
    rows=[]
    for name in ('stock','meshed','T1_restore','T2_restore','blackout'):
        top=TOPOLOGIES[name];d=np.array([.008*DEMAND]);g=np.array([PV+WIND]);state=np.tile([50.,10.],(2,1));p,checks,meta=optimise(d,g,[top],np.array([20.]),state,np.zeros(2),np.zeros(2),12,Policy('export',storage=False,shift=False,reactive=False));r,o,h,_=checks[0];row=dict(topology=name,available_mw=float(g.sum()),used_mw=float(p['g'].sum()),served_mw=float((d.real*p['f']).sum()),slack_mw=float(r['slack'].real),min_v=float(min(r['vm'][circuit(top).ids],default=np.nan)),max_v=float(max(r['vm'][circuit(top).ids],default=np.nan)),peak_hot=h,reverse_slack=bool(r['slack'].real<0),**meta)
        for j in range(14):row[f'p{j+1}']=p['s'][0,j].real;row[f'q{j+1}']=p['s'][0,j].imag
        rows.append(row)
    return pd.DataFrame(rows)

def replay_audit(path):
    h=pd.read_csv(path);rows=[];policies={p.name:p for p in POLICIES}
    for (w,e,p),group in h.groupby(['weather','event','policy']):
        d,g,tops,a,state=inputs(w,e);prev=np.zeros(2);remaining=np.full(2,TASK);policy=policies[p];assert np.array_equal(group.hour,np.arange(48))
        for row in group.itertuples(index=False):
            t=int(row.hour);top=tops[t];c=circuit(top);idx=c.ids-1;off=np.setdiff1d(np.arange(14),idx)
            if t%24==0:remaining[:]=TASK
            f=np.array([getattr(row,f'f{j+1}') for j in range(14)]);gen=np.array([getattr(row,f'g{j+1}') for j in range(14)]);s=np.array([complex(getattr(row,f'p{j+1}'),getattr(row,f'q{j+1}')) for j in range(14)])
            ch,dis,q,soc,flex=[np.array([getattr(row,f'{name}_battery{j+1}') for j in range(2)]) for name in ('ch','dis','q','soc','flex')]
            expect=d[t]*f-gen;expect[BUS]+=ch-dis+flex+1j*(TASK_TAN*flex-q);energy_error=max(abs(soc-prev-ETA*ch+dis/ETA));prev=soc.copy();remaining-=flex
            missed_error=abs(row.task_missed_mwh-(remaining.sum() if t%24==23 else 0.));allowed=8<=t%24<22 if policy.shift else 17<=t%24<19
            invalid=max(np.max(-f,initial=0),np.max(f-1,initial=0),np.max(-gen,initial=0),np.max(gen-(g[t] if policy.der else 0.),initial=0),np.max(abs(s[off]),initial=0),np.max(abs(f[off]),initial=0),np.max(abs(gen[off]),initial=0),np.max(-soc,initial=0),np.max(soc-EMAX,initial=0),np.max(-remaining,initial=0),np.max(flex-(TASKMAX if allowed else 0.),initial=0),np.max(np.hypot(ch-dis,q)-SMAX,initial=0),np.max(np.minimum(ch,dis),initial=0),np.max(ch-PMAX,initial=0),np.max(dis-PMAX,initial=0))
            r=solve(s,top,'fixed');lim=c.limit.copy();lim[:4]=np.repeat([row.cap1,row.cap2],2);oil=[];hot=[]
            for j,av in enumerate(top.transformers):state[j],oo,hh=thermal_step(state[j],max(r['current'][2*j:2*j+2]),a[t],av);oil.append(oo);hot.append(hh)
            bad=not r['ok'] or max(r['current']-lim)>1e-7 or min(r['vm'][c.ids],default=1.)<VMIN-1e-7 or max(r['vm'][c.ids],default=1.)>VMAX+1e-7 or max(hot)>HOT_MAX+1e-7 or max(oil)>OIL_MAX+1e-7
            mismatch=max(abs(s-expect));ens_error=abs(row.base_ens_mwh-d[t].real@(1-f));rows.append(dict(weather=w,event=e,policy=p,hour=t,net_error=mismatch,soc_error=energy_error,missed_error=missed_error,ens_error=ens_error,resource_violation=invalid,oil_error=abs(max(oil)-row.peak_oil),hot_error=abs(max(hot)-row.peak_hot),failed=bad or max(mismatch,energy_error,missed_error,ens_error,invalid)>1e-7))
    return pd.DataFrame(rows)

def main():
    out=Path('results/v067');a=signed_audit();a.to_csv(out/'signed_audit.csv',index=False);b=stress_export();b.to_csv(out/'export_stress.csv',index=False);print(a.select_dtypes('number').max(),b[['topology','slack_mw','used_mw']]);assert not a.failed.any() and b.reverse_slack.any()
    if (out/'hourly.csv').exists():
        d=replay_audit(out/'hourly.csv');d.to_csv(out/'independent_replay.csv',index=False);print(d.select_dtypes('number').max());assert not d.failed.any() and max(d.oil_error.max(),d.hot_error.max())<1e-7
if __name__=='__main__':main()
