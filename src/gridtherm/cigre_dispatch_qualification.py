"""v0.7.0-A: signed seed recovery integrated into the annual policy.
Frozen v0.6.9 implementation is unchanged. The new selector retains old feasible
points exactly; on rejection only, tries intermediate served-load fractions.
"""
from .cigre_reliability_refine import *
from .cigre_signed_seed_probe import recover_seed

@njit(cache=True)
def select70(load,inj,z,c,w,off,lim,con,ranked,recovery):
    f,s,k,mn,mx,ok=select_allocation(load,inj,z,c,w,off,lim,con,ranked)
    if ok or not ranked or not recovery:return f,s,k,mn,mx,ok,0,0
    # No division by zero in the recovery candidate. No positive load means
    # every point on the served-load ray equals the rejected zero-load point.
    if load.real.sum()<=1e-12:return f,s,k,mn,mx,ok,0,0
    f,s,k,mn,mx,ok=recover_seed(load,inj,z,c,w,off,lim,con)
    return f,s,k,mn,mx,ok,1,int(ok)

@njit(cache=True)
def simulate70(amb,load,renew,idx,Z,C,w,offset,limit,conn,av,dyn,der,buses,warm,extra,bus_extra,firm,ranked=True,reactive=False,recovery=True):
    n=len(amb);out=np.zeros((n,21));saved=np.zeros((n,14),np.complex128);soc=np.zeros(2);o=np.full(2,amb[0]+1.08*60*((1+8.67*.55**2)/9.67)**.8);g=np.full(2,1.10*1.1*16.4*.55**1.6)
    for h in range(n):
        j=idx[h];co=conn[j];lim=limit[j].copy();
        for a in range(2):lim[2*a:2*a+2]=cap(o[a],g[a],amb[h],av[j,a],dyn)
        req=load[h].copy();req[bus_extra]+=extra*(1+1j*.25);d=req*co;rr=renew[h]*co if der else np.zeros(14);inj=-rr.astype(np.complex128);ch=np.zeros(2);dis=np.zeros(2);firmuse=0.;qinv=np.zeros(2); attempts=0; rescued=0; rejected=0
        if firm>0 and co[bus_extra]:firmuse=min(firm,d[bus_extra].real);inj[bus_extra]-=firmuse
        f,served,k,mn,mx,ok,attempt,success=select70(d,inj,Z[j],C[j],w[j],offset[j],lim,co,ranked,recovery);attempts+=attempt;rescued+=success;rejected+=int(not ok)
        if not ok:
            rr[:]=0;inj[:]=0;firmuse=0.;f,served,k,mn,mx,ok,attempt,success=select70(d,inj,Z[j],C[j],w[j],offset[j],lim,co,ranked,recovery);attempts+=attempt;rescued+=success;rejected+=int(not ok)
        if buses[0]>=0:
            trial=inj.copy()
            if f<1-1e-9:
                for a in range(2):
                    if co[buses[a]]:dis[a]=min(PMAX,soc[a]*ETA);trial[buses[a]]-=dis[a]
                ff,ss,kk,mm,xx,good,attempt,success=select70(d,trial,Z[j],C[j],w[j],offset[j],lim,co,ranked,recovery);attempts+=attempt;rescued+=success;rejected+=int(not good)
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
                ff,ss,kk,mm,xx,good,attempt,success=select70(d,trial,Z[j],C[j],w[j],offset[j],lim,co,ranked,recovery);attempts+=attempt;rescued+=success;rejected+=int(not good)
                if good and ff>f+1e-9:f=ff;served=ss;k=kk;mn=mm;mx=xx;inj=trial;qinv=qtrial
        soc+=ETA*ch-dis/ETA;peak_o=-100.;peak_h=-100.
        for a in range(2):
            o[a],g[a],oo,hh=thermal(o[a],g[a],max(k[2*a],k[2*a+1]),amb[h],av[j,a]);peak_o=max(peak_o,oo);peak_h=max(peak_h,hh)
        saved[h]=served+inj
        bad=not ok or peak_o>OIL_MAX+1e-7 or peak_h>HOT_MAX+1e-7 or np.min(soc)<-1e-7 or np.max(soc)>EMAX+1e-7
        ens=req.real.sum()-served.real.sum();out[h]=np.array([max(0.,ens),peak_o,peak_h,mn,mx,rr.sum(),ch.sum(),dis.sum(),soc.sum(),1. if bad else 0.,f,max(k[:4]),max(k[4:]/limit[j,4:]),lim[0],lim[2],qinv[0],qinv[1],max(np.sqrt((ch-dis)**2+qinv**2)),attempts,rescued,rejected])
    if np.any(out[:warm,9]>0):raise RuntimeError("warm-up physical violation")
    return out[warm:],saved[warm:]

def sample(rep,mode,policy,h,code,a,caps,s):
    row=dict(rep=rep,mode=mode,policy=policy,hour=h,code=int(code),ambient=a,cap1=caps[0],cap2=caps[1]);row.update({f'p{i+1}':s[i].real for i in range(14)});row.update({f'q{i+1}':s[i].imag for i in range(14)});return row

def metrics(out,g):
    assert not np.any(out[:,9]) and np.all(np.isfinite(out))
    return dict(hours=len(out),ens=out[:,0].sum(),lole=int((out[:,0]>1e-6).sum()),renew_available=g.sum(),renew_used=out[:,5].sum(),charge=out[:,6].sum(),discharge=out[:,7].sum(),final_soc=out[-1,8],peak_oil=out[:,1].max(),peak_hot=out[:,2].max(),max_inverter=out[:,17].max(),seed_attempts=int(out[:,18].sum()),seed_rescues=int(out[:,19].sum()),allocation_rejections=int(out[:,20].sum()))

def audit_series(a,d,codes,out,s):
    from .cigre_study import thermal_step
    from .network_dispatch import steady_rises
    oo,gg=steady_rises(.55);state=np.tile([a[0]+1.08*oo,1.10*gg],(2,1));mx=np.zeros(6);soc=0.
    for h in range(len(a)):
        top=topology(int(codes[h]));c=circuit(top);v=solve(s[h],top);o=[];hp=[];lim=c.limit.copy();lim[:4]=np.repeat(out[h,13:15],2)
        for j,av in enumerate(top.transformers):state[j],x,y=thermal_step(state[j],max(v['current'][2*j:2*j+2]),a[h],av);o.append(x);hp.append(y)
        assert v['ok'] and np.all(v['current']<=lim+1e-7) and np.all(v['vm'][c.ids]>=VMIN-1e-7) and np.all(v['vm'][c.ids]<=VMAX+1e-7)
        assert max(o)<=OIL_MAX+1e-7 and max(hp)<=HOT_MAX+1e-7 and not out[h,9] and out[h,17]<=SMAX+1e-9
        soc+=ETA*out[h,6]-out[h,7]/ETA
        errs=[abs(max(o)-out[h,1]),abs(max(hp)-out[h,2]),abs(soc-out[h,8]),abs(s[h].real.sum()-(d[h].real.sum()-out[h,0]-out[h,5]+out[h,6]-out[h,7])),v['balance'],abs(max(v['current'][:4])-out[h,11])];mx=np.maximum(mx,errs)
        assert not(out[h,6]>1e-8 and out[h,7]>1e-8)
    assert max(mx)<1e-6
    return dict(zip(('oil_error','hot_error','soc_error','active_injection_error','balance','current_error'),map(float,mx)))

def annual_job(rep):
    import time
    mode='shared_weather';a,d,g,codes,_,_=trajectory(rep,mode);m=matrices(codes);args=(a,d,g,*m,True,True,np.array([4,9]),0,0.,0,0.,True,True)
    rows=[];samples=[];audits=[]
    for recovery,label in [(False,'ranked_069'),(True,'ranked_seed_070a')]:
        t=time.perf_counter();out,s=simulate70(*args,recovery);elapsed=time.perf_counter()-t;assert not out[:,9].any()
        rows.append(dict(rep=rep,mode=mode,policy=label,runtime_s=elapsed,warm_seed_attempts=int(out[:WARM,18].sum()),warm_seed_rescues=int(out[:WARM,19].sum()),**metrics(out[WARM:],g[WARM:])))
        if rep==0 and recovery:audits.append(dict(rep=rep,mode=mode,policy=label,hours=len(a),**audit_series(a,d,codes,out,s)))
        ids=np.unique(np.r_[np.arange(WARM,len(a),197),np.argsort(out[WARM:,0])[-8:]+WARM,np.flatnonzero(out[WARM:,19]>0)[:50]+WARM])
        samples.extend(sample(rep,mode,label,int(h-WARM),codes[h],a[h],out[h,13:15],s[h]) for h in ids)
    return rows,samples,audits

EPISODES=(('cold','none'),('cold','T1'),('mild','T2'),('hot','none'),('hot','T1'),('hot','line'))
def episode(weather,event):
    from .cigre_der import inputs,forecast,optimise,Policy,HORIZON
    from .network_dispatch import steady_rises
    import time
    d,g,_,a,_=inputs(weather,event);codes=np.zeros(len(a),np.int64);codes[28:36]={'none':0,'T1':1,'T2':2,'line':8}[event];tops=[topology(int(c)) for c in codes];start=24;end=48;sl=slice(start,end);m=matrices(codes[sl]);args=(a[sl],d[sl],g[sl],*m,True,True,np.array([4,9]),0,0.,0,0.,True,True)
    rows=[];hourly=[];samples=[]
    for recovery,label in [(False,'ranked_069'),(True,'ranked_seed_070a')]:
        t=time.perf_counter();out,s=simulate70(*args,recovery);elapsed=time.perf_counter()-t;rows.append(dict(weather=weather,event=event,policy=label,runtime_s=elapsed,**metrics(out,g[sl])));audit_series(a[sl],d[sl],codes[sl],out,s)
        for i,h in enumerate(range(start,end)):
            hourly.append(dict(weather=weather,event=event,policy=label,hour=h,ens=out[i,0],soc=out[i,8],renew_used=out[i,5],charge=out[i,6],discharge=out[i,7],peak_oil=out[i,1],peak_hot=out[i,2],seed_rescues=int(out[i,19])))
            samples.append(sample(0,weather+'_'+event,label,h,codes[h],a[h],out[i,13:15],s[i]))
    policy=Policy('mpc_no_task',shift=False);oo,gg=steady_rises(.55);state=np.tile([a[start]+1.08*oo,1.10*gg],(2,1));soc=np.zeros(2);remaining=np.zeros(2);t=time.perf_counter();mp=[];refine_count=0;refine_errors=0
    for h in range(start,end):
        df,gf,tf,af=forecast(d,g,tops,a,h,min(h+HORIZON,end),False);pl,checks,meta=optimise(df,gf,tf,af,state,soc,remaining,h,policy);r,o,hot,state=checks[0];prev=soc.copy();soc=pl['soc'][0].copy();assert np.max(abs(soc-prev-ETA*pl['ch'][0]+pl['dis'][0]/ETA))<1e-7 and np.all(soc>=-1e-7) and np.all(soc<=EMAX+1e-7);assert not np.any((pl['ch'][0]>1e-8)&(pl['dis'][0]>1e-8));assert np.max(abs(pl['flex']))<1e-8
        s=pl['s'][0];fixed=solve(s,tops[h],'fixed');assert fixed['ok'] and max(abs(r['v']-fixed['v']))<1e-7;refine_count+=int(meta['refined']);refine_errors+=bool(meta['refine_error'])
        x=dict(weather=weather,event=event,policy='mpc_no_task',hour=h,ens=float(d[h].real@(1-pl['f'][0])),soc=float(soc.sum()),renew_used=float(pl['g'][0].sum()),charge=float(pl['ch'][0].sum()),discharge=float(pl['dis'][0].sum()),peak_oil=o,peak_hot=hot,seed_rescues=0);mp.append(x);hourly.append(x);samples.append(sample(0,weather+'_'+event,'mpc_no_task',h,codes[h],a[h],pl['k'][0],s))
    x=pd.DataFrame(mp);rows.append(dict(weather=weather,event=event,policy='mpc_no_task',hours=len(x),ens=x.ens.sum(),lole=int((x.ens>1e-6).sum()),renew_available=g[sl].sum(),renew_used=x.renew_used.sum(),charge=x.charge.sum(),discharge=x.discharge.sum(),final_soc=x.soc.iloc[-1],peak_oil=x.peak_oil.max(),peak_hot=x.peak_hot.max(),runtime_s=time.perf_counter()-t,refined_hours=refine_count,refine_errors=refine_errors))
    return rows,hourly,samples

def stress():
    rows=[];samples=[]
    for code in (0,1,2,4,8,3):
        _,Z,C,w,off,lim,co,av=matrices(np.array([code]));args=(Z[0],C[0],w[0],off[0],lim[0],co[0]);top=topology(code)
        for scale in (.02,.05,.1,.7,1.,1.1,1.3):
            for gen in (.5,1.,1.5):
                d=DEMAND*scale*co[0];inj=-(PV+WIND).astype(complex)*co[0]*gen;old=select70(d,inj,*args,True,False);new=select70(d,inj,*args,True,True);row=dict(code=code,load_scale=scale,gen_scale=gen,original_ok=old[5],recovered_ok=new[5],attempt=new[6],rescue=new[7],original_served=old[1].real.sum() if old[5] else np.nan,recovered_served=new[1].real.sum() if new[5] else np.nan)
                if new[5]:
                    v=solve(new[1]+inj,top);assert v['ok'] and np.all(v['vm'][circuit(top).ids]>=VMIN-1e-7) and np.all(v['vm'][circuit(top).ids]<=VMAX+1e-7) and np.all(v['current']<=lim[0]+1e-7);row.update(slack_p=v['slack'].real,current_error=max(abs(v['current']-new[2])));samples.append(sample(0,'stress','ranked_seed_070a',len(rows),code,18.,lim[0,[0,2]],new[1]+inj))
                rows.append(row)
    return rows,samples

def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor,as_completed
    p=argparse.ArgumentParser();p.add_argument('--years',type=int,default=4);p.add_argument('--workers',type=int,default=3);p.add_argument('--out',default='results/v070a');p.add_argument('--part',choices=['annual','episode','stress','all'],default='all');args=p.parse_args();dest=Path(args.out);dest.mkdir(parents=True,exist_ok=True)
    a,d,g,codes,_,_=trajectory(0,'shared_weather',2,0);simulate70(a,d,g,*matrices(codes),True,True,np.array([4,9]),0,0.,0,0.,True,True,True)
    if args.part in ('stress','all'):
        rows,samples=stress();pd.DataFrame(rows).to_csv(dest/'stress.csv',index=False);pd.DataFrame(samples).to_csv(dest/'stress_sample.csv',index=False);print('stress complete',len(rows),flush=True)
    if args.part in ('annual','all'):
        rows=[];samples=[];audits=[]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            fs={pool.submit(annual_job,r):r for r in range(args.years)}
            for f in as_completed(fs):
                a,b,c=f.result();rows+=a;samples+=b;audits+=c;print('annual complete',fs[f],flush=True);pd.DataFrame(rows).sort_values(['rep','policy']).to_csv(dest/'annual.csv',index=False);pd.DataFrame(samples).sort_values(['rep','policy','hour']).to_csv(dest/'annual_sample.csv',index=False);(dest/'annual_audit.json').write_text(json.dumps(audits,indent=2)+'\n')
    if args.part in ('episode','all'):
        rows=[];hourly=[];samples=[]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            fs={pool.submit(episode,*j):j for j in EPISODES}
            for f in as_completed(fs):
                a,b,c=f.result();rows+=a;hourly+=b;samples+=c;print('episode complete',fs[f],flush=True);pd.DataFrame(rows).sort_values(['weather','event','policy']).to_csv(dest/'episode.csv',index=False);pd.DataFrame(hourly).sort_values(['weather','event','policy','hour']).to_csv(dest/'episode_hourly.csv',index=False);pd.DataFrame(samples).sort_values(['mode','policy','hour']).to_csv(dest/'episode_sample.csv',index=False)
if __name__=='__main__':main()
