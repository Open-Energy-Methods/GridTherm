"""v0.6.9 accelerated dispatch study. All accepted points undergo nonlinear AC checks.
Greedy allocation is a heuristic; comparisons against load-only adaptive OPF use identical limits.
"""
from .cigre_reliability import *
from .cigre_reliability import simulate as baseline_simulate
from .cigre_opf import adaptive
from itertools import product
import hashlib

MODES69=(*MODES,'shared_unaligned')
SMAX=1.2

def trajectory(rep,mode,hours=HOURS,warm=WARM):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep]));n=hours+warm;t=np.arange(-warm,hours);hod=t%24
    uw=rng.random((n,18));ua=rng.random((n,17));err=rng.normal(size=(n,4));weather=markov_weather(uw[:,0]);p,match,_=transitions()
    if mode=='matched_constant':drivers=np.zeros((n,17),np.int8);p=np.tile(match[None],(2,1,1,1))
    elif mode=='independent_weather':drivers=np.column_stack([markov_weather(uw[:,j+1]) for j in range(17)])
    elif mode=='shared_weather':drivers=np.tile(weather[:,None],(1,17))
    elif mode=='shared_unaligned':drivers=np.tile(markov_weather(uw[:,1])[:,None],(1,17))
    else:raise ValueError(mode)
    d=outages(ua,drivers,p);season=np.cos(2*np.pi*(t-24*200)/HOURS)
    amb=12+16*season+3*np.cos(2*np.pi*(hod-15)/24)+weather*np.where(season<0,-5.,5.)+.6*err[:,0]
    factor=.52+.22*np.exp(-((hod-8)/3)**2)+.43*np.exp(-((hod-18)/4)**2)+.004*np.maximum(12-amb,0)+.005*np.maximum(amb-24,0)+.045*weather+.015*err[:,1]
    load=np.maximum(factor[:,None]*(1+.02*err[:,2,None]),.1)*DEMAND[None,:]
    pv=np.maximum(0,np.sin(np.pi*(hod-6)/12))*np.clip(.65+.2*season-.25*weather+.12*err[:,2],0,1)
    wind=np.clip(.45+.25*weather+.18*np.sin(t*2*np.pi/79)+.14*err[:,3],0,1);renew=pv[:,None]*PV+wind[:,None]*WIND
    codes=d.astype(np.int64)@(1<<np.arange(17));return amb,load,renew,codes,weather,d

@njit(cache=True)
def fill_bus(served,load,inj,z,c,w,off,lim,con,b,k,mn,mx):
    add=load[b]-served[b]
    if abs(add)<1e-8:return served,k,mn,mx
    trial=served.copy();trial[b]+=add
    good,kk,mm,xx,v=flow(trial+inj,z,c,w,off,lim,con)
    if good:return trial,kk,mm,xx
    lo=0.;hi=1.
    for i in range(10):
        x=(lo+hi)/2;trial=served.copy();trial[b]+=x*add
        good,kk,mm,xx,v=flow(trial+inj,z,c,w,off,lim,con)
        if good:lo=x;k=kk;mn=mm;mx=xx
        else:hi=x
    trial=served.copy();trial[b]+=lo*add
    return trial,k,mn,mx

@njit(cache=True)
def ranked_allocate(load,inj,z,c,w,off,lim,con):
    f,served,k,mn,mx,ok=allocation(load,inj,z,c,w,off,lim,con,True)
    total=load.real.sum()
    if not ok or f>=1-1e-9:return f,served,k,mn,mx,ok
    # Prefer low voltage-impact load increments. The proxy is a ranking only,
    # never used as a certificate. Include original head-priority solution.
    score=np.full(14,1e9)
    for b in range(14):
        if load[b].real>1e-9:score[b]=np.max(np.abs(z[:,b]*load[b]/load[b].real))
    order=np.argsort(score)
    for b in order:
        served,k,mn,mx=fill_bus(served,load,inj,z,c,w,off,lim,con,b,k,mn,mx)
    # Alternative head-first seed can undo the proportional allocation's
    # implicit restriction. Pick only a better, actually feasible candidate.
    good,kk,mm,xx,v=flow(inj,z,c,w,off,lim,con)
    if good:
        alt=np.zeros(14,np.complex128)
        for b in order:
            alt,kk,mm,xx=fill_bus(alt,load,inj,z,c,w,off,lim,con,b,kk,mm,xx)
        if alt.real.sum()>served.real.sum()+1e-9:served=alt;k=kk;mn=mm;mx=xx
    return served.real.sum()/total if total>1e-12 else 1.,served,k,mn,mx,True

@njit(cache=True)
def select_allocation(load,inj,z,c,w,off,lim,con,ranked):
    if ranked:return ranked_allocate(load,inj,z,c,w,off,lim,con)
    return allocation(load,inj,z,c,w,off,lim,con,True)

@njit(cache=True)
def simulate69(amb,load,renew,idx,Z,C,w,offset,limit,conn,av,dyn,der,buses,warm,extra,bus_extra,firm,ranked=True,reactive=False):
    n=len(amb);out=np.zeros((n,18));saved=np.zeros((n,14),np.complex128);soc=np.zeros(2);o=np.full(2,amb[0]+1.08*60*((1+8.67*.55**2)/9.67)**.8);g=np.full(2,1.10*1.1*16.4*.55**1.6)
    for h in range(n):
        j=idx[h];co=conn[j];lim=limit[j].copy();
        for a in range(2):lim[2*a:2*a+2]=cap(o[a],g[a],amb[h],av[j,a],dyn)
        req=load[h].copy();req[bus_extra]+=extra*(1+1j*.25);d=req*co;rr=renew[h]*co if der else np.zeros(14);inj=-rr.astype(np.complex128);ch=np.zeros(2);dis=np.zeros(2);firmuse=0.;qinv=np.zeros(2)
        if firm>0 and co[bus_extra]:firmuse=min(firm,d[bus_extra].real);inj[bus_extra]-=firmuse
        f,served,k,mn,mx,ok=select_allocation(d,inj,Z[j],C[j],w[j],offset[j],lim,co,ranked)
        if not ok:
            rr[:]=0;inj[:]=0;firmuse=0.;f,served,k,mn,mx,ok=select_allocation(d,inj,Z[j],C[j],w[j],offset[j],lim,co,ranked)
        if buses[0]>=0:
            trial=inj.copy()
            if f<1-1e-9:
                for a in range(2):
                    if co[buses[a]]:dis[a]=min(PMAX,soc[a]*ETA);trial[buses[a]]-=dis[a]
                ff,ss,kk,mm,xx,good=select_allocation(d,trial,Z[j],C[j],w[j],offset[j],lim,co,ranked)
                if good and ff>f+1e-9:f=ff;served=ss;k=kk;mn=mm;mx=xx;inj=trial
                else:dis[:]=0
            elif req.real.sum()<.8*DEMAND.real.sum():
                for a in range(2):
                    if co[buses[a]]:ch[a]=min(PMAX,(EMAX-soc[a])/ETA);trial[buses[a]]+=ch[a]
                good,kk,mm,xx,v=flow(d+trial,Z[j],C[j],w[j],offset[j],lim,co)
                if good:k=kk;mn=mm;mx=xx;inj=trial
                else:ch[:]=0
        # Trial reactive injections are allowed even at zero SOC; only when
        # energized. For a battery already discharging, preserve P and cap Q
        # using its actual apparent-power rating. Do not mix with charging.
        if reactive and buses[0]>=0 and f<1-1e-9 and ch.sum()<1e-9:
            for sign in (1.,-1.):
                trial=inj.copy();qtrial=np.zeros(2)
                for a in range(2):
                    if co[buses[a]]:
                        qtrial[a]=sign*np.sqrt(max(0.,SMAX**2-dis[a]**2));trial[buses[a]]-=1j*(qtrial[a]-qinv[a])
                ff,ss,kk,mm,xx,good=select_allocation(d,trial,Z[j],C[j],w[j],offset[j],lim,co,ranked)
                if good and ff>f+1e-9:f=ff;served=ss;k=kk;mn=mm;mx=xx;inj=trial;qinv=qtrial
        soc+=ETA*ch-dis/ETA;peak_o=-100.;peak_h=-100.
        for a in range(2):
            o[a],g[a],oo,hh=thermal(o[a],g[a],max(k[2*a],k[2*a+1]),amb[h],av[j,a]);peak_o=max(peak_o,oo);peak_h=max(peak_h,hh)
        saved[h]=served+inj
        bad=not ok or peak_o>OIL_MAX+1e-7 or peak_h>HOT_MAX+1e-7 or np.min(soc)<-1e-7 or np.max(soc)>EMAX+1e-7
        ens=req.real.sum()-served.real.sum();out[h]=np.array([max(0.,ens),peak_o,peak_h,mn,mx,rr.sum(),ch.sum(),dis.sum(),soc.sum(),1. if bad else 0.,f,max(k[:4]),max(k[4:]/limit[j,4:]),lim[0],lim[2],qinv[0],qinv[1],max(np.sqrt((ch-dis)**2+qinv**2))])
    if np.any(out[:warm,9]>0):raise RuntimeError("warm-up physical violation")
    return out[warm:],saved[warm:]


def sample_row(rep,mode,policy,h,code,a,out,s):
    r=dict(rep=rep,mode=mode,policy=policy,hour=h,code=int(code),ambient=a,cap1=out[13],cap2=out[14],min_v=out[3] if len(circuit(topology(int(code))).ids) else np.nan,max_v=out[4] if len(circuit(topology(int(code))).ids) else np.nan)
    r.update({f'p{i+1}':s[i].real for i in range(14)});r.update({f'q{i+1}':s[i].imag for i in range(14)});return r

POL69={'static_head':(False,False,(-1,-1),False,False),'static_ranked':(False,False,(-1,-1),True,False),'thermal_ranked':(True,False,(-1,-1),True,False),'der_ranked':(True,True,(-1,-1),True,False),'storage_head':(True,True,(4,9),False,False),'storage_ranked':(True,True,(4,9),True,False),'storage_PQ':(True,True,(4,9),True,True)}

def run69(rep,mode,policy,hours=HOURS,warm=WARM,extra=0.,bus_extra=0,firm=0.):
    a,d,r,codes,weather,down=trajectory(rep,mode,hours,warm);m=matrices(codes);dyn,der,buses,ranked,q=POL69[policy];out,s=simulate69(a,d,r,*m,dyn,der,np.array(buses),warm,extra,bus_extra,firm,ranked,q)
    if out[:,9].sum():raise RuntimeError(f'physical violation {rep} {mode} {policy}: {np.flatnonzero(out[:,9])[:10]}')
    e=out[:,0];event=e>1e-6;starts=event&~np.r_[False,event[:-1]]
    row=dict(rep=rep,mode=mode,policy=policy,eens=e.sum(),lole=event.sum(),events=starts.sum(),peak_oil=out[:,1].max(),peak_hot=out[:,2].max(),charge=out[:,6].sum(),discharge=out[:,7].sum(),final_soc=out[-1,8],violations=int(out[:,9].sum()),both_down=down[warm:,:2].all(1).sum(),q_hours=int(np.any(abs(out[:,15:17])>1e-9,axis=1).sum()),max_inverter=out[:,17].max())
    ids=np.unique(np.r_[np.arange(0,hours,197),np.argsort(e)[-8:],np.argsort(out[:,2])[-8:]]) if rep==0 else []
    samples=[sample_row(rep,mode,policy,int(h),codes[warm+h],a[warm+h],out[h],s[h]) for h in ids]
    return row,samples

def static_audit(n=72):
    # Fixed demand and thermal current bounds; no DER or SOC. Not a comparison
    # between annual controller and multi-period MPC. Use annual inputs plus
    # deliberately sampled outage topology to avoid a normal-only audit.
    a,d,r,codes,_,_=trajectory(0,'shared_weather');rng=np.random.default_rng(6901);rows=[]
    for i in range(n):
        h=int(rng.integers(WARM,len(a)));code=int([0,1,2,4,8,1|2][i%6]);top=topology(code);_,Z,C,w,off,lim,co,av=matrices(np.array([code]));limits=lim[0].copy();limits[:4]=np.repeat(np.where(av[0],1. if i%2 else 1.3,0.),2);load=d[h]*co[0];inj=np.zeros(14,complex);args=(load,inj,Z[0],C[0],w[0],off[0],limits,co[0]);f0,s0,*_=allocation(*args,False);f1,s1,*_=allocation(*args,True);f2,s2,*_=ranked_allocate(*args);ref,_=adaptive(d[h],top,limits)
        val=[s0.real.sum(),s1.real.sum(),s2.real.sum(),d[h].real@ref];rec=dict(case=i,hour=h-WARM,code=code,cap=limits[0],demand=d[h].real.sum(),proportional=val[0],head=val[1],ranked=val[2],adaptive=val[3]);rows.append(rec)
    return pd.DataFrame(rows)

def exact_rare_event(n=50000):
    # Exact joint stationary distribution for 2 transformers and shared weather.
    # Independent categorical samples, NOT chronological importance sampling.
    p,_,m=transitions();states=np.array(list(product(range(2),repeat=3)));P=np.array([[WEATHER[x[0],y[0]]*p[x[0],0,x[1],y[1]]*p[x[0],1,x[2],y[2]] for y in states] for x in states]);pi=stationary(P);event=(states[:,1]*states[:,2]).astype(bool);prob=pi[event].sum();q=.5*pi+.5*np.where(event,pi/prob,0.);rng=np.random.default_rng(6902);rows=[]
    for kind,proposal in [('ordinary',pi),('mixture_IS',q)]:
        ids=rng.choice(len(pi),n,p=proposal);weights=pi[ids]/proposal[ids];x=event[ids]*weights;rows.append(dict(method=kind,n=n,exact=prob,estimate=x.mean(),se=x.std(ddof=1)/np.sqrt(n),event_draws=int(event[ids].sum()),ess=weights.sum()**2/(weights@weights)))
    return pd.DataFrame(rows)

def main():
    import argparse,time
    from concurrent.futures import ProcessPoolExecutor,as_completed
    p=argparse.ArgumentParser();p.add_argument('--years',type=int,default=4);p.add_argument('--hours',type=int,default=HOURS);p.add_argument('--workers',type=int,default=4);p.add_argument('--out',default='results/v069');p.add_argument('--static-only',action='store_true');a=p.parse_args();dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True)
    static_audit().to_csv(dest/'static.csv',index=False);exact_rare_event().to_csv(dest/'rare_event.csv',index=False)
    if a.static_only:return
    # Focused factorial: full policy comparison under shared weather; P-Q policy
    # across four availability models. Common random numbers by replicate.
    jobs=[(rep,mode,policy,a.hours) for rep in range(a.years) for mode in MODES69 for policy in (POL69 if mode=='shared_weather' else ('storage_PQ',))];rows=[];samples=[];start=time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        fs={pool.submit(run69,*j):j for j in jobs}
        for f in as_completed(fs):
            row,ss=f.result();rows.append(row);samples.extend(ss);print(len(rows),len(jobs),fs[f],round(time.time()-start,1),flush=True);pd.DataFrame(rows).sort_values(['rep','mode','policy']).to_csv(dest/'annual.csv',index=False)
            if samples:pd.DataFrame(samples).sort_values(['rep','mode','policy','hour']).to_csv(dest/'sample.csv',index=False)
    (dest/'metadata.json').write_text(json.dumps(dict(years=a.years,hours=a.hours,warm=WARM,simulations=len(rows),scored_hours=len(rows)*a.hours),indent=2)+'\n')
if __name__=='__main__':main()
