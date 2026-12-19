"""Signed-injection CIGRE flexibility MPC, synthetic research benchmark."""
from dataclasses import dataclass
from pathlib import Path
from itertools import product
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix,vstack
from .cigre_mv import BASE_MVA,VMIN,VMAX,DEMAND,Topology,circuit,solve,check
from .cigre_opf import realmap,unpack
from .cigre_study import thermal_step
from .network_dispatch import LP,BASE,KNOTS,secants,steady_rises,K_MAX,HOT_MAX,OIL_MAX
PV=np.zeros(14);PV[[2,3,4,5,7,8,9,10]]=[.02,.02,.03,.03,.03,.03,.04,.01]
WIND=np.zeros(14);WIND[6]=1.5
BUS=np.array([4,9]); EMAX=3.; PMAX=1.; SMAX=1.2; ETA=.95
TASK=.6; TASKMAX=.3; TASK_TAN=np.tan(np.arccos(.97)); M=32; ANG=2*np.pi*np.arange(M)/M; COS=np.cos(np.pi/M); HORIZON=3
@dataclass(frozen=True)
class Policy:
    name:str
    dynamic:bool=True
    der:bool=True
    storage:bool=True
    shift:bool=True
    reactive:bool=True
    perfect:bool=False
POLICIES=(Policy('static_no_der',False,False,False,False,False),Policy('thermal_no_der',True,False,False,False,False),Policy('thermal_der',True,True,False,False,False),Policy('thermal_der_storage',True,True,True,False,True),Policy('coordinated'),Policy('perfect_coordinated',perfect=True))
class SparseLP(LP):
    def __init__(self):super().__init__();self.blocks=[]
    def block(self,A,ids,b,kids,kcoef):
        i,j=np.nonzero(abs(A)>1e-15);r,c=np.nonzero(kcoef);self.blocks.append((np.r_[i,r],np.r_[np.asarray(ids)[j],np.asarray(kids)[c]],np.r_[A[i,j],kcoef[r,c]],np.asarray(b)))
    def solve(self):
        A,b=self.matrix(self.eq);U,v=self.matrix(self.ub);blocks=[U];rhs=[v]
        for r,c,x,z in self.blocks:blocks.append(coo_matrix((x,(r,c)),shape=(len(z),len(self.c))).tocsr());rhs.append(z)
        U=vstack(blocks,format='csr');v=np.concatenate(rhs)
        res=linprog(self.c,A_ub=U,b_ub=v,A_eq=A,b_eq=b,bounds=self.bounds,method='highs',options={'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8})
        if not res.success:raise RuntimeError(res.message)
        if max(np.max(U@res.x-v,initial=0),np.max(abs(A@res.x-b),initial=0))>2e-7:raise RuntimeError('LP residual')
        return res.x

def signed_bounds(top,anchor,r):
    """Independent signed delta P,Q (MW/MVAr) and absolute auxiliaries; centered contraction certificate."""
    c=circuit(top);ids=c.ids;n=len(ids);m=2*n
    if not n:return np.empty((0,0)),np.empty(0),np.empty((0,2))
    if not 0<r<.5:raise ValueError('radius')
    s0=np.asarray(anchor)[ids-1]/BASE_MVA;ref=solve(anchor,top)
    if not ref['ok']:raise RuntimeError('invalid anchor')
    v=ref['v'][ids];B=c.Z/np.conj(v)[None,:]/v[:,None]
    L=realmap(B*np.conj(s0)[None,:]);A=unpack(np.linalg.solve(L,np.r_[B.real,B.imag]));D=unpack(np.linalg.solve(L,np.r_[-B.imag,B.real]));U=(A-1j*D)/2;V=(A+1j*D)/2
    lin=np.c_[-(U+V),1j*(U-V)]/BASE_MVA;gain=abs(U)+abs(V);H=c.C[:,ids]*v[None,:];il=H@lin;ig=abs(H@U)+abs(H@V)
    e0=(c.w-c.Z@np.conj(s0/v)-v)/v;off=unpack(np.linalg.solve(L,np.r_[e0.real,e0.imag]));ic=c.C@ref['v'];io=H@off
    E=np.tile(gain,(1,2))*r/((1-r)*BASE_MVA);e=gain@(abs(s0)*r*r/(1-r))+abs(off);EI=np.tile(ig,(1,2))*r/((1-r)*BASE_MVA);ei=ig@(abs(s0)*r*r/(1-r))+abs(io)
    rows=[];rhs=[];ks=[]
    def add(a,t,b,k=None):rows.append(np.c_[a,t]);rhs.append(np.broadcast_to(b,(len(a),)));ks.append(np.zeros((len(a),2)) if k is None else k)
    eye=np.eye(m);add(eye,-eye,0.);add(-eye,-eye,0.)
    add(np.zeros((n,m)),np.tile(gain,(1,2))/(BASE_MVA*(1-r)**2),.999-gain@(abs(s0)*(2*r+r*r)/(1-r)**2));add(-lin.real,E,1-VMIN/abs(v)-e)
    for th in ANG:add(np.real(lin*np.exp(-1j*th)),E,r*COS-e)
    active=np.flatnonzero(np.any(abs(c.C)>0,axis=1));kmap=np.zeros((len(active),2));base=c.limit[active].copy()
    for j,i in enumerate(active):
        if i<4:kmap[j,i//2]=-COS;base[j]=0.
    for th in ANG+np.pi/M:
        add(np.real(lin*np.exp(-1j*th)),E,VMAX*COS/abs(v)-np.cos(th)-e)
        ph=np.exp(-1j*(th+np.angle(ic[active])));add(np.real(il[active]*ph[:,None]),EI[active],base*COS-np.real(ic[active]*ph)-ei[active],kmap)
    return np.vstack(rows),np.concatenate(rhs),np.vstack(ks)

def make_plan(demand,renew,tops,ambient,state,soc0,remaining,hour,policy,anchors=None,radius=.035):
    N=len(tops);lp=SparseLP();shape=(N,2);hours=(hour+np.arange(N))%24
    con=np.array([np.isin(np.arange(1,15),circuit(t).ids) for t in tops]);bc=con[:,BUS]
    f=lp.var((N,14),hi=con,cost=-demand.real);g=lp.var((N,14),hi=renew*con if policy.der else 0.,cost=-.002)
    normal=np.array([all(t.transformers) and not t.failed_lines for t in tops]);charge_mode=(demand.real.sum(1)<.82*DEMAND.real.sum())&normal
    ch=lp.var(shape,hi=PMAX*bc*charge_mode[:,None] if policy.storage else 0.,cost=.006);dis=lp.var(shape,hi=PMAX*bc*(~charge_mode[:,None]) if policy.storage else 0.,cost=.006)
    q=lp.var(shape,lo=-SMAX*bc if policy.reactive else 0.,hi=SMAX*bc if policy.reactive else 0.);aq=lp.var(shape,hi=SMAX*bc if policy.reactive else 0.,cost=.0003);soc=lp.var(shape,hi=EMAX if policy.storage else 0.)
    allowed=((hours>=8)&(hours<22)) if policy.shift else ((hours>=17)&(hours<19));flex=lp.var(shape,hi=TASKMAX*bc*allowed[:,None],cost=-1.00001)
    k=lp.var(shape,hi=np.array([t.transformers for t in tops])*(K_MAX if policy.dynamic else 1.),cost=1e-5);ro=lp.var(shape,cost=1e-7);rg=lp.var(shape,cost=1e-7)
    oil=lp.var((4*N+1,2),lo=-100.,hi=OIL_MAX-1e-4);grad=lp.var((4*N+1,2),hi=150.)
    mo,bo=secants(1.08*steady_rises(KNOTS)[0]);mg,bg=secants(1.10*steady_rises(KNOTS)[1]);ao,ag=np.exp(-15*BASE.rates()[:2])
    for j in range(2):
        lp.row([(oil[0,j],1.)],state[j,0],True);lp.row([(grad[0,j],1.)],state[j,1],True);lp.row([(flex[t,j],1.) for t in range(N)],remaining[j]);lp.c[soc[-1,j]]-=.05
    for t,top in enumerate(tops):
        c=circuit(top);idx=c.ids-1;n=len(idx);anchor=np.zeros(14,complex) if anchors is None else anchors[t]
        if n:
            x=lp.var((2*n,),lo=-60.,hi=60.);u=lp.var((2*n,),hi=60.,cost=1e-7);A,b,K=signed_bounds(top,anchor,radius);lp.block(A,np.r_[x,u],b,k[t],K)
            for i,j in enumerate(idx):
                rp=[(x[i],1.),(f[t,j],-demand[t,j].real),(g[t,j],1.)];rq=[(x[n+i],1.),(f[t,j],-demand[t,j].imag)]
                if j in BUS:
                    z=int(np.flatnonzero(BUS==j)[0]);rp += [(ch[t,z],-1.),(dis[t,z],1.),(flex[t,z],-1.)];rq += [(q[t,z],1.),(flex[t,z],-TASK_TAN)]
                lp.row(rp,-anchor[j].real,True);lp.row(rq,-anchor[j].imag,True)
        for j,av in enumerate(top.transformers):
            eq=[(soc[t,j],1.),(ch[t,j],-ETA),(dis[t,j],1/ETA)]
            if t:eq.append((soc[t-1,j],-1.))
            lp.row(eq,0. if t else soc0[j],True);lp.row([(q[t,j],1.),(aq[t,j],-1.)],0.);lp.row([(q[t,j],-1.),(aq[t,j],-1.)],0.)
            for th in ANG:lp.row([(ch[t,j],np.cos(th)),(dis[t,j],-np.cos(th)),(q[t,j],np.sin(th))],SMAX*COS)
            if av:
                for m,b0 in zip(mo,bo):lp.row([(k[t,j],m),(ro[t,j],-1.)],-b0)
                for m,b0 in zip(mg,bg):lp.row([(k[t,j],m),(rg[t,j],-1.)],-b0)
            else:lp.row([(ro[t,j],1.)],0.,True);lp.row([(rg[t,j],1.)],0.,True)
            for z in range(4*t,4*t+4):
                lp.row([(oil[z+1,j],1.),(oil[z,j],-ao),(ro[t,j],-(1-ao))],(1-ao)*ambient[t],True);lp.row([(grad[z+1,j],1.),(grad[z,j],-ag),(rg[t,j],-(1-ag))],0.,True)
                for a,b0 in product((z,z+1),repeat=2):lp.row([(oil[a,j],1.),(grad[b0,j],1.)],HOT_MAX-1e-4)
    x=lp.solve();out={name:x[ids] for name,ids in [('f',f),('g',g),('ch',ch),('dis',dis),('q',q),('soc',soc),('flex',flex),('k',k)]};out['s']=demand*out['f']-out['g'];out['s'][:,BUS]+=out['ch']-out['dis']+out['flex']+1j*(TASK_TAN*out['flex']-out['q'])
    out['score']=float(np.sum(demand.real*out['f'])+1.00001*out['flex'].sum()+.002*out['g'].sum()-.006*(out['ch']+out['dis']).sum()-.0003*abs(out['q']).sum()+.05*out['soc'][-1].sum());return out

def validate_plan(plan,tops,ambient,state):
    state=state.copy();rows=[]
    for t,top in enumerate(tops):
        c=circuit(top);limits=c.limit.copy();limits[:4]=np.repeat(plan['k'][t],2);r,bad=check(plan['s'][t],top,limits);o=[];h=[]
        for j,av in enumerate(top.transformers):
            state[j],a,b=thermal_step(state[j],max(r['current'][2*j:2*j+2]),ambient[t],av);o.append(a);h.append(b)
        if bad or max(o)>OIL_MAX+1e-7 or max(h)>HOT_MAX+1e-7:raise RuntimeError('plan physical replay failed')
        if max(np.hypot(plan['ch'][t]-plan['dis'][t],plan['q'][t]))>SMAX+1e-7:raise RuntimeError('inverter limit')
        rows.append((r,max(o),max(h),state.copy()))
    return rows

def optimise(demand,renew,tops,ambient,state,soc,remaining,hour,policy):
    base=make_plan(demand,renew,tops,ambient,state,soc,remaining,hour,policy,radius=.16);checks=validate_plan(base,tops,ambient,state);best=base;accepted=False;error=''
    try:
        new=make_plan(demand,renew,tops,ambient,state,soc,remaining,hour,policy,base['s'],.025);check1=validate_plan(new,tops,ambient,state)
        if new['score']>base['score']+1e-7:best,checks,accepted=new,check1,True
    except RuntimeError as exc:error=str(exc)
    return best,checks,dict(refined=accepted,refine_error=error,score_gain=best['score']-base['score'])

def inputs(weather,event,seed=6707,hours=48):
    rng=np.random.default_rng(seed+100*('cold','mild','hot').index(weather)+('none','T1','T2','line').index(event));t=np.arange(hours);h=t%24;amb0={'cold':-5.,'mild':18.,'hot':34.}[weather]
    ambient=amb0+3*np.cos(2*np.pi*(h-15)/24)+rng.normal(0,.35,hours);factor=.63+.30*np.exp(-((h-8)/3)**2)+.55*np.exp(-((h-18)/4)**2)
    demand=DEMAND[None,:]*factor[:,None]*np.clip(1+rng.normal(0,.025,(hours,14)),.88,1.12);pv=np.maximum(0,np.sin(np.pi*(h-6)/12))*np.clip(.85+rng.normal(0,.12,hours),.1,1.);wind=np.clip(.55+.20*np.sin(2*np.pi*(t+3)/19)+rng.normal(0,.12,hours),0,1);renew=pv[:,None]*PV+wind[:,None]*WIND
    tops=[Topology((event!='T1',event!='T2'),(False,False,True),(1,) if event=='line' else ()) if 28<=i<36 and event!='none' else Topology() for i in t];o,g=steady_rises(.55);state=np.tile([ambient[0]+1.08*o,1.10*g],(2,1));return demand,renew,tops,ambient,state

def forecast(d,g,tops,a,h,end,perfect=False):
    if perfect:return d[h:end].copy(),g[h:end].copy(),tops[h:end],a[h:end].copy()
    ts=np.arange(h,end);hod=ts%24;factor=.63+.30*np.exp(-((hod-8)/3)**2)+.55*np.exp(-((hod-18)/4)**2);df=DEMAND[None,:]*factor[:,None];af=a[h]+3*(np.cos(2*np.pi*(hod-15)/24)-np.cos(2*np.pi*(h%24-15)/24));gf=np.maximum(0,np.sin(np.pi*(hod-6)/12))[:,None]*.85*PV+g[h,6]/1.5*WIND
    if h>=24:df=d[ts-24].copy();af=a[ts-24].copy();gf=g[ts-24].copy()
    decay=np.exp(-(ts-h)/4);df+=(d[h]-df[0])*decay[:,None];af+=(a[h]-af[0])*decay;gf+=(g[h]-gf[0])*decay[:,None];df[0]=d[h];af[0]=a[h];gf[0]=g[h]
    return np.maximum(df.real,0)+1j*np.maximum(df.imag,0),np.clip(gf,0,PV+WIND),[tops[h]]*len(ts),af

def replay(weather,event,policy,hours=48):
    d,g,tops,a,state=inputs(weather,event,hours=hours);soc=np.zeros(2);remaining=np.full(2,TASK);rows=[]
    for h in range(hours):
        if h%24==0:remaining[:]=TASK
        end=min(h+HORIZON,(h//24+1)*24,hours);df,gf,tf,af=forecast(d,g,tops,a,h,end,policy.perfect);pl,checks,meta=optimise(df,gf,tf,af,state,soc,remaining,h,policy);r,o,hot,state=checks[0];top=tops[h];c=circuit(top)
        assert tf[0]==top and np.max(abs(df[0]-d[h]))<1e-10
        prev=soc.copy();soc=pl['soc'][0].copy();task=pl['flex'][0].copy();remaining=np.maximum(0,remaining-task);missed=float(remaining.sum()) if h%24==23 or h==hours-1 else 0.
        baseens=float(d[h].real@(1-pl['f'][0]));available=float(g[h].sum()) if policy.der else 0.;curtail=available-pl['g'][0].sum();fixed=solve(pl['s'][0],top,'fixed');assert fixed['ok']
        row=dict(weather=weather,event=event,policy=policy.name,hour=h,requested_mw=float(d[h].real.sum()),base_ens_mwh=baseens,task_served_mwh=float(task.sum()),task_missed_mwh=missed,ens_mwh=baseens+missed,renew_available_mwh=available,renew_used_mwh=float(pl['g'][0].sum()),renew_curtail_mwh=float(curtail),charge_mwh=float(pl['ch'][0].sum()),discharge_mwh=float(pl['dis'][0].sum()),soc_mwh=float(soc.sum()),q_support_mvar=float(pl['q'][0].sum()),max_inverter_mva=float(max(np.hypot(pl['ch'][0]-pl['dis'][0],pl['q'][0]))),soc_error=float(max(abs(soc-prev-ETA*pl['ch'][0]+pl['dis'][0]/ETA))),peak_oil=o,peak_hot=hot,cap1=pl['k'][0,0],cap2=pl['k'][0,1],min_v=float(min(r['vm'][c.ids],default=np.nan)),max_v=float(max(r['vm'][c.ids],default=np.nan)),max_line_loading=float(max(r['current'][4:]/c.limit[4:])),max_current=float(max(r['current'][:4])),slack_p=float(r['slack'].real),slack_q=float(r['slack'].imag),balance=float(r['balance']),voltage_diff=float(max(abs(r['v']-fixed['v']))),current_diff=float(max(abs(r['current']-fixed['current']))),reverse_buses=int(sum(pl['s'][0].real< -1e-7)),reverse_slack=bool(r['slack'].real< -1e-7),simultaneous=bool(np.any((pl['ch'][0]>1e-8)&(pl['dis'][0]>1e-8))),**meta)
        for j in range(14):row[f'p{j+1}']=pl['s'][0,j].real;row[f'q{j+1}']=pl['s'][0,j].imag;row[f'f{j+1}']=pl['f'][0,j];row[f'g{j+1}']=pl['g'][0,j]
        for j in range(2):
            for name in ('ch','dis','q','soc','flex'):row[f'{name}_battery{j+1}']=pl[name][0,j]
        rows.append(row)
    return rows

def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor,as_completed
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=3);p.add_argument('--smoke',action='store_true');p.add_argument('--subset',action='store_true');args=p.parse_args();out=Path('results/v067');out.mkdir(parents=True,exist_ok=True)
    jobs=list(product(('cold','mild','hot'),('none','T1','T2','line'),POLICIES))
    if args.subset:jobs=[(w,e,p) for w,e in [('cold','none'),('cold','T1'),('mild','T2'),('hot','none'),('hot','T1'),('hot','line')] for p in POLICIES]
    if args.smoke:jobs=[('hot','T1',POLICIES[4])]
    folder=out/('smoke' if args.smoke else 'checkpoints');folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs={pool.submit(replay,w,e,pol):(w,e,pol.name) for w,e,pol in jobs if not (folder/f'{w}_{e}_{pol.name}.csv').exists()}
        for f in as_completed(fs):
            w,e,pol=fs[f];rows=f.result();pd.DataFrame(rows).to_csv(folder/f'{w}_{e}_{pol}.csv',index=False);print('Completed',w,e,pol,flush=True)
    h=pd.concat([pd.read_csv(folder/f'{w}_{e}_{p.name}.csv') for w,e,p in jobs],ignore_index=True);h.to_csv(out/('smoke.csv' if args.smoke else 'hourly.csv'),index=False)
    if args.smoke:return
    s=h.groupby(['weather','event','policy']).agg(ens_mwh=('ens_mwh','sum'),base_ens=('base_ens_mwh','sum'),task_missed=('task_missed_mwh','sum'),renew_used=('renew_used_mwh','sum'),renew_curtail=('renew_curtail_mwh','sum'),battery_charge=('charge_mwh','sum'),battery_discharge=('discharge_mwh','sum'),final_soc=('soc_mwh','last'),peak_hot=('peak_hot','max'),peak_oil=('peak_oil','max'),refined_hours=('refined','sum'),reverse_hours=('reverse_buses',lambda x:int((x>0).sum()))).reset_index();s.to_csv(out/'scenario_metrics.csv',index=False);summary=s.groupby('policy').mean(numeric_only=True).reset_index();summary.to_csv(out/'summary.csv',index=False);print(summary.to_string(index=False),flush=True)
    assert not h.simultaneous.any() and h.soc_error.max()<1e-7 and h.peak_hot.max()<=HOT_MAX+1e-7 and h.peak_oil.max()<=OIL_MAX+1e-7 and h.max_line_loading.max()<=1+1e-6 and h.max_inverter_mva.max()<=SMAX+1e-7
    meta=dict(hours=len(h),scenarios=len(jobs),refinements=int(h.refined.sum()),refine_failures=int(h.refine_error.notna().sum()),max_soc_error=float(h.soc_error.max()),max_voltage_difference=float(h.voltage_diff.max()),max_current_difference=float(h.current_diff.max()),max_balance=float(h.balance.max()),max_hot=float(h.peak_hot.max()),max_oil=float(h.peak_oil.max()),max_inverter=float(h.max_inverter_mva.max()),reverse_bus_hours=int((h.reverse_buses>0).sum()),reverse_slack_hours=int(h.reverse_slack.sum()),external_pandapower_executed=False);(out/'audit.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta)
if __name__=='__main__':main()
