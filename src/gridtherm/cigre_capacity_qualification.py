"""Instrumented v0.6.9 policy; unchanged decisions at default ratings.
Ideal dedicated local backup serves previously unserved load without grid injection,
including during grid disconnection. It is not grid-dependent injection EFC.
"""
from .cigre_reliability_refine import *
from concurrent.futures import ProcessPoolExecutor, as_completed

@njit(cache=True)
def simulate_capacity(amb,load,renew,idx,Z,C,w,offset,limit,conn,av,dyn,der,buses,warm,extra,bus_extra,firm,ranked=True,reactive=False,power=1.,energy=3.,inverter=1.2):
    n=len(amb);out=np.zeros((n,18));saved=np.zeros((n,14),np.complex128);unmet=np.zeros((n,14));soc=np.zeros(2);o=np.full(2,amb[0]+1.08*60*((1+8.67*.55**2)/9.67)**.8);g=np.full(2,1.10*1.1*16.4*.55**1.6)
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
                    if co[buses[a]]:dis[a]=min(power,soc[a]*ETA);trial[buses[a]]-=dis[a]
                ff,ss,kk,mm,xx,good=select_allocation(d,trial,Z[j],C[j],w[j],offset[j],lim,co,ranked)
                if good and ff>f+1e-9:f=ff;served=ss;k=kk;mn=mm;mx=xx;inj=trial
                else:dis[:]=0
            elif req.real.sum()<.8*DEMAND.real.sum():
                for a in range(2):
                    if co[buses[a]]:ch[a]=min(power,(energy-soc[a])/ETA);trial[buses[a]]+=ch[a]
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
                        qtrial[a]=sign*np.sqrt(max(0.,inverter**2-dis[a]**2));trial[buses[a]]-=1j*(qtrial[a]-qinv[a])
                ff,ss,kk,mm,xx,good=select_allocation(d,trial,Z[j],C[j],w[j],offset[j],lim,co,ranked)
                if good and ff>f+1e-9:f=ff;served=ss;k=kk;mn=mm;mx=xx;inj=trial;qinv=qtrial
        soc+=ETA*ch-dis/ETA;peak_o=-100.;peak_h=-100.
        for a in range(2):
            o[a],g[a],oo,hh=thermal(o[a],g[a],max(k[2*a],k[2*a+1]),amb[h],av[j,a]);peak_o=max(peak_o,oo);peak_h=max(peak_h,hh)
        saved[h]=served+inj;unmet[h]=np.maximum(req.real-served.real,0.)
        bad=not ok or peak_o>OIL_MAX+1e-7 or peak_h>HOT_MAX+1e-7 or np.min(soc)<-1e-7 or np.max(soc)>energy+1e-7
        ens=req.real.sum()-served.real.sum();out[h]=np.array([max(0.,ens),peak_o,peak_h,mn,mx,rr.sum(),ch.sum(),dis.sum(),soc.sum(),1. if bad else 0.,f,max(k[:4]),max(k[4:]/limit[j,4:]),lim[0],lim[2],qinv[0],qinv[1],max(np.sqrt((ch-dis)**2+qinv**2))])
    if np.any(out[:warm,9]>0):raise RuntimeError("warm-up physical violation")
    return out[warm:],saved[warm:],unmet[warm:]


LEVELS=np.array([0.,.125,.25,.5,.75,1.,1.5,2.,3.,4.,6.,8.])
CONFIGS=(("no_storage",0.,0.),("nominal",1.,3.),("short",1.,1.),("long",1.,6.),("half_power",.5,3.),("double_power",2.,3.))

def backup_risk(unmet,bus,level,energized=None):
    """Dedicated backup cannot export or alter the frozen grid trajectory."""
    u=np.asarray(unmet); local=u[:,bus]; eligible=np.ones(len(u),bool) if energized is None else np.asarray(energized,bool)
    net=u.sum(1)-np.minimum(local,level)*eligible
    return float(net.sum()),int((net>1e-6).sum())

def run_capacity(rep,mode,configs):
    a,d,r,codes,_,_=trajectory(rep,mode);m=matrices(codes);rows=[];back=[];hourly=[]
    for name,p,e in configs:
        dyn,der,buses,ranked,q=POL69['der_ranked' if name=='no_storage' else 'storage_PQ']
        out,s,u=simulate_capacity(a,d,r,*m,dyn,der,np.array(buses),WARM,0.,0,0.,ranked,q,p,e,1.2*p)
        assert not out[:,9].any() and np.max(np.abs(u.sum(1)-out[:,0]))<1e-8
        assert np.max(out[:,17])<=1.2*p+1e-8
        row=dict(rep=rep,mode=mode,config=name,power_each=p,energy_each=e,eens=out[:,0].sum(),lole=(out[:,0]>1e-6).sum(),final_soc=out[-1,8],charge=out[:,6].sum(),discharge=out[:,7].sum(),peak_hot=out[:,2].max(),peak_oil=out[:,1].max(),violations=int(out[:,9].sum()),max_inverter=out[:,17].max())
        rows.append(row)
        if name=='no_storage':
            energized=m[6][m[0][WARM:]]
            for bus in (0,9,11):
                for level in LEVELS:
                    for scope,mask in [('dedicated_island_capable',None),('dedicated_energized_only',energized[:,bus])]:
                        ens,lole=backup_risk(u,bus,level,mask);back.append(dict(rep=rep,mode=mode,bus=bus+1,mw=level,scope=scope,eens=ens,lole=lole))
            for h in np.flatnonzero(u.sum(1)>1e-6):
                hourly.append(dict(rep=rep,mode=mode,hour=h,eens=u[h].sum(),**{f'unmet_bus{j+1}':u[h,j] for j in (0,9,11)},**{f'energized_bus{j+1}':bool(energized[h,j]) for j in (0,9,11)}))
    return rows,back,hourly

def main():
    import argparse,time
    p=argparse.ArgumentParser();p.add_argument('--years',type=int,default=4);p.add_argument('--workers',type=int,default=4);p.add_argument('--out',type=Path,default=Path('results/v070d'));args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[];back=[];hourly=[];start=time.time();jobs=[(rep,mode,CONFIGS if mode=='shared_weather' else CONFIGS[:2]) for rep in range(args.years) for mode in ('shared_weather','matched_constant')]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs={pool.submit(run_capacity,*j):j[:2] for j in jobs}
        for f in as_completed(fs):
            x,y,z=f.result();rows+=x;back+=y;hourly+=z
            for data,name,keys in [(rows,'cigre_storage_annual.csv',['rep','mode','config']),(back,'cigre_backup_annual.csv',['rep','mode','bus','scope','mw']),(hourly,'cigre_unmet_hourly.csv',['rep','mode','hour'])]:pd.DataFrame(data).sort_values(keys).to_csv(args.out/name,index=False)
            print('completed',fs[f],len(rows),'policy-years',round(time.time()-start,1),flush=True)
if __name__=='__main__':main()
