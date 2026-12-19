"""Synthetic annual CIGRE adequacy pilot. Causal proportional-load AC heuristic, not MPC.
Each accepted dispatch is checked by nonlinear fixed point; no optimality claim.
"""
from pathlib import Path
import argparse,json,time
import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import t as student_t
from .cigre_mv import Topology,circuit,DEMAND,BASE_MVA,SLACK,VMIN,VMAX,LINES,solve
from .cigre_der import PV,WIND
from .reliability import ct_transition,stationary,WEATHER,markov_weather
from .network_dispatch import K_MAX,HOT_MAX,OIL_MAX
HOURS=8760; WARM=720; SEED=680019; ETA=.95; EMAX=3.; PMAX=1.
MODES=('matched_constant','independent_weather','shared_weather')
POLICIES={'static':(False,False,(-1,-1)), 'thermal':(True,False,(-1,-1)), 'thermal_der':(True,True,(-1,-1)), 'storage_original':(True,True,(4,9)), 'storage_heads':(True,True,(0,11)), 'storage_second':(True,True,(11,13))}
# Two transformers followed by 15 lines. Accelerated synthetic rates /hour.
LAM=np.array([[.00025]*2+[.000045]*15,[.005]*2+[.001]*15]); MU=np.array([[.125]*2+[.20]*15,[.04]*2+[.06]*15])

def transitions():
    p=np.array([[ct_transition(LAM[w,j],MU[w,j]) for j in range(17)] for w in range(2)])
    matched=[];marg=[]
    for j in range(17):
        a=np.array([[WEATHER[w,v]*p[w,j,d,e] for v in range(2) for e in range(2)] for w in range(2) for d in range(2)])
        pi=stationary(a);u=pi[[1,3]].sum();f=pi[0]*p[0,j,0,1]+pi[2]*p[1,j,0,1];matched.append([[1-f/(1-u),f/(1-u)],[f/u,1-f/u]]);marg.append((u,f))
    return p,np.array(matched),np.array(marg)

@njit(cache=True)
def outages(u,drivers,p):
    d=np.zeros(u.shape,np.int8)
    for h in range(1,len(u)):
        for j in range(17):d[h,j]=u[h,j]<p[drivers[h-1,j],j,d[h-1,j],1]
    return d

def trajectory(rep,mode,hours=HOURS,warm=WARM):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep]));n=hours+warm;t=np.arange(-warm,hours);hod=t%24
    uw=rng.random((n,18));ua=rng.random((n,17));err=rng.normal(size=(n,4));weather=markov_weather(uw[:,0]);p,match,_=transitions()
    if mode=='matched_constant':drivers=np.zeros((n,17),np.int8);p=np.tile(match[None],(2,1,1,1))
    elif mode=='independent_weather':drivers=np.column_stack([markov_weather(uw[:,j+1]) for j in range(17)])
    elif mode=='shared_weather':drivers=np.tile(weather[:,None],(1,17))
    else:raise ValueError(mode)
    d=outages(ua,drivers,p);season=np.cos(2*np.pi*(t-24*200)/HOURS)
    amb=12+16*season+3*np.cos(2*np.pi*(hod-15)/24)+weather*np.where(season<0,-5.,5.)+.6*err[:,0]
    factor=.52+.22*np.exp(-((hod-8)/3)**2)+.43*np.exp(-((hod-18)/4)**2)+.004*np.maximum(12-amb,0)+.005*np.maximum(amb-24,0)+.045*weather+.015*err[:,1]
    load=np.maximum(factor[:,None]*(1+.02*err[:,2,None]),.1)*DEMAND[None,:]
    pv=np.maximum(0,np.sin(np.pi*(hod-6)/12))*np.clip(.65+.2*season-.25*weather+.12*err[:,2],0,1)
    wind=np.clip(.45+.25*weather+.18*np.sin(t*2*np.pi/79)+.14*err[:,3],0,1);renew=pv[:,None]*PV+wind[:,None]*WIND
    codes=d.astype(np.int64)@(1<<np.arange(17));return amb,load,renew,codes,weather,d

def topology(code):
    av=tuple(not bool(code&(1<<i)) for i in range(2));failed=tuple(i for i in range(15) if code&(1<<(i+2)))
    # Instantaneous ideal restoration: close all healthy ties on active feeder/transformer loss.
    restore=not all(av) or any(i<12 for i in failed)
    ties=tuple(restore and i not in failed for i in range(12,15));return Topology(av,ties,failed)

def matrices(codes):
    unique,idx=np.unique(codes,return_inverse=True);n=len(unique);Z=np.zeros((n,14,14),complex);C=np.zeros((n,34,14),complex);w=np.ones((n,14),complex);offset=np.zeros((n,34),complex);lim=np.zeros((n,34));con=np.zeros((n,14),bool);av=np.zeros((n,2),bool)
    for i,code in enumerate(unique):
        top=topology(int(code));c=circuit(top);j=c.ids-1;Z[i][np.ix_(j,j)]=c.Z;w[i,j]=c.w;C[i]=c.C[:,1:];offset[i]=c.C[:,0]*SLACK;lim[i]=c.limit;con[i,j]=True;av[i]=top.transformers
    return idx,Z,C,w,offset,lim,con,av

@njit(cache=True)
def flow(s,z,c,w,off,lim,con):
    v=w.copy();valid=False
    for it in range(80):
        u=w-z@np.conj(s/v)/BASE_MVA
        if np.max(np.abs(u-v))<1e-11:v=u;valid=True;break
        v=u
        if np.min(np.abs(v))<.4:break
    k=np.abs(off+c@v);mn=2.;mx=0.
    for j in range(14):
        if con[j]:mn=min(mn,abs(v[j]));mx=max(mx,abs(v[j]))
    ok=valid and mn>=VMIN+1e-7 and mx<=VMAX-1e-7 and np.all(k<=lim+1e-9)
    return ok,k,mn,mx,v

@njit(cache=True)
def thermal(o,g,k,a,on):
    eo=a+1.08*60*((1+8.67*k*k)/9.67)**.8 if on else a;eg=1.10*1.1*16.4*k**1.6 if on else 0.
    po=o;pg=g;oil=o;hot=o+g;ao=np.exp(-15/180);ag=np.exp(-15/8)
    for j in range(4):
        no=eo+(po-eo)*ao;ng=eg+(pg-eg)*ag;oil=max(oil,no);hot=max(hot,max(po,no)+max(pg,ng));po=no;pg=ng
    return po,pg,oil,hot

@njit(cache=True)
def cap(o,g,a,on,dyn):
    if not on:return 0.
    hi=K_MAX if dyn else 1.;lo=0.
    _,_,oo,hh=thermal(o,g,hi,a,on)
    if oo<=OIL_MAX-1e-5 and hh<=HOT_MAX-1e-5:return hi
    for i in range(17):
        mid=(lo+hi)/2;_,_,oo,hh=thermal(o,g,mid,a,on)
        if oo<=OIL_MAX-1e-5 and hh<=HOT_MAX-1e-5:lo=mid
        else:hi=mid
    return lo

@njit(cache=True)
def allocate(load,inj,z,c,w,off,lim,con):
    # Feasible proportional served-load ray. Retain only explicitly feasible points;
    # bisection is a heuristic, not a proof of monotonicity for signed injections.
    ok,k,mn,mx,v=flow(load+inj,z,c,w,off,lim,con)
    if ok:return 1.,k,mn,mx,True
    ok,k,mn,mx,v=flow(inj,z,c,w,off,lim,con)
    if not ok:return 0.,k,mn,mx,False
    lo=0.;hi=1.
    for i in range(11):
        m=(lo+hi)/2;ok,kk,mm,xx,v=flow(load*m+inj,z,c,w,off,lim,con)
        if ok:lo=m;k=kk;mn=mm;mx=xx
        else:hi=m
    return lo,k,mn,mx,True

@njit(cache=True)
def allocation(load,inj,z,c,w,off,lim,con,refine):
    f,k,mn,mx,ok=allocate(load,inj,z,c,w,off,lim,con);served=load*f
    if refine and ok and f<1-1e-9:
        # Sensitivity: after common proportional allocation, grant feasible
        # residual demand first to the two transformer-head buses, only.
        for b in (0,11):
            add=load[b]-served[b]
            if abs(add)<1e-10:continue
            trial=served.copy();trial[b]+=add
            good,kk,mm,xx,v=flow(trial+inj,z,c,w,off,lim,con)
            if good:served=trial;k=kk;mn=mm;mx=xx;continue
            lo=0.;hi=1.
            for i in range(10):
                x=(lo+hi)/2;trial=served.copy();trial[b]+=x*add
                good,kk,mm,xx,v=flow(trial+inj,z,c,w,off,lim,con)
                if good:lo=x;k=kk;mn=mm;mx=xx
                else:hi=x
            served[b]+=lo*add
        f=served.real.sum()/load.real.sum() if load.real.sum()>1e-12 else 1.
    return f,served,k,mn,mx,ok

@njit(cache=True)
def simulate(amb,load,renew,idx,Z,C,w,offset,limit,conn,av,dyn,der,buses,warm,extra,bus_extra,firm,refine=False):
    n=len(amb);out=np.zeros((n,15));saved=np.zeros((n,14),np.complex128);soc=np.zeros(2);o=np.full(2,amb[0]+1.08*60*((1+8.67*.55**2)/9.67)**.8);g=np.full(2,1.10*1.1*16.4*.55**1.6)
    for h in range(n):
        j=idx[h];co=conn[j];lim=limit[j].copy();
        for a in range(2):lim[2*a:2*a+2]=cap(o[a],g[a],amb[h],av[j,a],dyn)
        req=load[h].copy();req[bus_extra]+=extra*(1+1j*.25);d=req*co;rr=renew[h]*co if der else np.zeros(14);inj=-rr.astype(np.complex128);ch=np.zeros(2);dis=np.zeros(2);firmuse=0.
        if firm>0 and co[bus_extra]:firmuse=min(firm,d[bus_extra].real);inj[bus_extra]-=firmuse
        f,served,k,mn,mx,ok=allocation(d,inj,Z[j],C[j],w[j],offset[j],lim,co,refine)
        if not ok:
            rr[:]=0;inj[:]=0;firmuse=0.;f,served,k,mn,mx,ok=allocation(d,inj,Z[j],C[j],w[j],offset[j],lim,co,refine)
        if buses[0]>=0:
            trial=inj.copy()
            if f<1-1e-9:
                for a in range(2):
                    if co[buses[a]]:dis[a]=min(PMAX,soc[a]*ETA);trial[buses[a]]-=dis[a]
                ff,ss,kk,mm,xx,good=allocation(d,trial,Z[j],C[j],w[j],offset[j],lim,co,refine)
                if good and ff>f+1e-9:f=ff;served=ss;k=kk;mn=mm;mx=xx;inj=trial
                else:dis[:]=0
            elif req.real.sum()<.8*DEMAND.real.sum():
                for a in range(2):
                    if co[buses[a]]:ch[a]=min(PMAX,(EMAX-soc[a])/ETA);trial[buses[a]]+=ch[a]
                good,kk,mm,xx,v=flow(d+trial,Z[j],C[j],w[j],offset[j],lim,co)
                if good:k=kk;mn=mm;mx=xx;inj=trial
                else:ch[:]=0
        soc+=ETA*ch-dis/ETA;peak_o=-100.;peak_h=-100.
        for a in range(2):
            o[a],g[a],oo,hh=thermal(o[a],g[a],max(k[2*a],k[2*a+1]),amb[h],av[j,a]);peak_o=max(peak_o,oo);peak_h=max(peak_h,hh)
        saved[h]=served+inj
        bad=not ok or peak_o>OIL_MAX+1e-7 or peak_h>HOT_MAX+1e-7 or np.min(soc)<-1e-7 or np.max(soc)>EMAX+1e-7
        ens=req.real.sum()-served.real.sum();out[h]=np.array([max(0.,ens),peak_o,peak_h,mn,mx,rr.sum(),ch.sum(),dis.sum(),soc.sum(),1. if bad else 0.,f,max(k[:4]),max(k[4:]/limit[j,4:]),lim[0],lim[2]])
    if np.any(out[:warm,9]>0):raise RuntimeError("warm-up physical violation")
    return out[warm:],saved[warm:]

def run(rep,mode,policy,hours=HOURS,warm=WARM,extra=0.,bus_extra=0,firm=0.,refine=False):
    a,d,r,codes,weather,down=trajectory(rep,mode,hours,warm);m=matrices(codes);dyn,der,buses=POLICIES[policy];out,s=simulate(a,d,r,*m,dyn,der,np.array(buses),warm,extra,bus_extra,firm,refine)
    if out[:,9].sum():raise RuntimeError(f'physical violation {rep} {mode} {policy}: {np.flatnonzero(out[:,9])[:10]}')
    e=out[:,0];event=e>1e-6;starts=event&~np.r_[False,event[:-1]];ends=event&~np.r_[event[1:],False];severity=np.array([e[i:j+1].sum() for i,j in zip(np.flatnonzero(starts),np.flatnonzero(ends))]);return out,s,(a[warm:],codes[warm:],weather[warm:],down[warm:]),dict(rep=rep,mode=mode,policy=policy,refine=refine,extra=extra,bus=bus_extra+1,firm=firm,eens=e.sum(),lole=event.sum(),events=starts.sum(),max_event=severity.max(initial=0),event_p95=np.quantile(severity,.95) if len(severity) else 0.,event_p99=np.quantile(severity,.99) if len(severity) else 0.,peak_oil=out[:,1].max(),peak_hot=out[:,2].max(),charge=out[:,6].sum(),discharge=out[:,7].sum(),final_soc=out[-1,8],violations=int(out[:,9].sum()),transformer_down=down[warm:,:2].sum(),both_down=down[warm:,:2].all(1).sum(),line_down=down[warm:,2:].sum(),stress=weather[warm:].sum())

def run_year(rep,hours):
    rows=[];samples=[]
    for mode in MODES:
        for pol in POLICIES:
            out,s,meta,row=run(rep,mode,pol,hours);rows.append(row)
            if rep==0:
                # deterministic sample plus all outage/low voltage extremes, bounded file size
                a,codes,_,_=meta;ids=np.unique(np.r_[np.arange(0,len(out),97),np.argsort(out[:,0])[-10:],np.argsort(out[:,2])[-10:]])
                for h in ids:
                    rec=dict(rep=rep,mode=mode,policy=pol,hour=int(h),code=int(codes[h]),ambient=a[h],cap1=out[h,13],cap2=out[h,14],min_v=out[h,3] if len(circuit(topology(int(codes[h]))).ids) else np.nan,max_v=out[h,4] if len(circuit(topology(int(codes[h]))).ids) else np.nan);rec.update({f'p{i+1}':s[h,i].real for i in range(14)});rec.update({f'q{i+1}':s[h,i].imag for i in range(14)});samples.append(rec)
    return rows,samples

def main():
    p=argparse.ArgumentParser();p.add_argument('--years',type=int,default=8);p.add_argument('--workers',type=int,default=3);p.add_argument('--hours',type=int,default=HOURS);p.add_argument('--out',default='results/v068');args=p.parse_args();dest=Path(args.out);dest.mkdir(parents=True,exist_ok=True);rows=[];samples=[];start=time.time()
    from concurrent.futures import ProcessPoolExecutor,as_completed
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_year,rep,args.hours):rep for rep in range(args.years)}
        for f in as_completed(futures):
            rr,ss=f.result();rows.extend(rr);samples.extend(ss);print('completed year',futures[f],'seconds',round(time.time()-start,1),flush=True)
            pd.DataFrame(rows).sort_values(['rep','mode','policy']).to_csv(dest/'annual.csv',index=False);pd.DataFrame(samples).sort_values(['rep','mode','policy','hour']).to_csv(dest/'sample.csv',index=False) if samples else None
    rows=sorted(rows,key=lambda x:(x['rep'],x['mode'],x['policy']))
    df=pd.DataFrame(rows);summary=df.groupby(['mode','policy']).agg(years=('eens','size'),eens=('eens','mean'),lole=('lole','mean'),events=('events','mean'),max_event=('max_event','mean'),peak_hot=('peak_hot','max'),peak_oil=('peak_oil','max'),both_down=('both_down','mean')).reset_index();summary.to_csv(dest/'summary.csv',index=False)
    pairs=[]
    for mode in MODES:
        x=df[df['mode']==mode].pivot(index='rep',columns='policy',values='eens')
        for pol in POLICIES:
            z=x['thermal_der']-x[pol];se=z.std(ddof=1)/np.sqrt(len(z));q=student_t.ppf(.975,len(z)-1);pairs.append(dict(mode=mode,policy=pol,mean=z.mean(),low=z.mean()-q*se,high=z.mean()+q*se))
    pd.DataFrame(pairs).to_csv(dest/'paired.csv',index=False);print(summary.to_string(index=False),flush=True)
    _,_,m=transitions();(dest/'metadata.json').write_text(json.dumps(dict(seed=SEED,years=args.years,hours=args.hours,warm=WARM,simulations=len(df),scored_hours=len(df)*args.hours,violations=int(df.violations.sum()),stationary_marginals=m.tolist(),external=False),indent=2)+'\n')
if __name__=='__main__':main()
