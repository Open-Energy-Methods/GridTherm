"""A3: parameterised CIGRE electrothermal MPC pilot; historical solver unchanged."""
from dataclasses import dataclass
from itertools import product
import numpy as np
from .cigre_der import (SparseLP, signed_bounds, BUS, ETA, TASKMAX, TASK_TAN, ANG, COS, Policy, forecast, inputs)
from .cigre_mv import DEMAND, circuit, check, solve
from .cigre_study import thermal_step
from .network_dispatch import BASE,KNOTS,secants,steady_rises,K_MAX,HOT_MAX,OIL_MAX

def make_plan(demand,renew,tops,ambient,state,soc0,remaining,hour,policy,anchors=None,radius=.035,*,power,energy,inverter,reserve):
    N=len(tops);lp=SparseLP();shape=(N,2);hours=(hour+np.arange(N))%24
    con=np.array([np.isin(np.arange(1,15),circuit(t).ids) for t in tops]);bc=con[:,BUS]
    f=lp.var((N,14),hi=con,cost=-demand.real);g=lp.var((N,14),hi=renew*con if policy.der else 0.,cost=-.002)
    normal=np.array([all(t.transformers) and not t.failed_lines for t in tops]);charge_mode=(demand.real.sum(1)<.82*DEMAND.real.sum())&normal
    ch=lp.var(shape,hi=power*bc*charge_mode[:,None] if policy.storage else 0.,cost=.006);dis=lp.var(shape,hi=power*bc*(~charge_mode[:,None]) if policy.storage else 0.,cost=.006)
    q=lp.var(shape,lo=-inverter*bc if policy.reactive else 0.,hi=inverter*bc if policy.reactive else 0.);aq=lp.var(shape,hi=inverter*bc if policy.reactive else 0.,cost=.0003);soc=lp.var(shape,hi=energy if policy.storage else 0.)
    allowed=((hours>=8)&(hours<22)) if policy.shift else ((hours>=17)&(hours<19));flex=lp.var(shape,hi=TASKMAX*bc*allowed[:,None],cost=-1.00001)
    k=lp.var(shape,hi=np.array([t.transformers for t in tops])*(K_MAX if policy.dynamic else 1.),cost=1e-5);ro=lp.var(shape,cost=1e-7);rg=lp.var(shape,cost=1e-7)
    oil=lp.var((4*N+1,2),lo=-100.,hi=OIL_MAX-1e-4);grad=lp.var((4*N+1,2),hi=150.)
    mo,bo=secants(1.08*steady_rises(KNOTS)[0]);mg,bg=secants(1.10*steady_rises(KNOTS)[1]);ao,ag=np.exp(-15*BASE.rates()[:2])
    for j in range(2):
        lp.row([(oil[0,j],1.)],state[j,0],True);lp.row([(grad[0,j],1.)],state[j,1],True);lp.row([(flex[t,j],1.) for t in range(N)],remaining[j]);lp.c[soc[-1,j]]-=reserve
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
            for th in ANG:lp.row([(ch[t,j],np.cos(th)),(dis[t,j],-np.cos(th)),(q[t,j],np.sin(th))],inverter*COS)
            if av:
                for m,b0 in zip(mo,bo):lp.row([(k[t,j],m),(ro[t,j],-1.)],-b0)
                for m,b0 in zip(mg,bg):lp.row([(k[t,j],m),(rg[t,j],-1.)],-b0)
            else:lp.row([(ro[t,j],1.)],0.,True);lp.row([(rg[t,j],1.)],0.,True)
            for z in range(4*t,4*t+4):
                lp.row([(oil[z+1,j],1.),(oil[z,j],-ao),(ro[t,j],-(1-ao))],(1-ao)*ambient[t],True);lp.row([(grad[z+1,j],1.),(grad[z,j],-ag),(rg[t,j],-(1-ag))],0.,True)
                for a,b0 in product((z,z+1),repeat=2):lp.row([(oil[a,j],1.),(grad[b0,j],1.)],HOT_MAX-1e-4)
    x=lp.solve();out={name:x[ids] for name,ids in [('f',f),('g',g),('ch',ch),('dis',dis),('q',q),('soc',soc),('flex',flex),('k',k)]};out['s']=demand*out['f']-out['g'];out['s'][:,BUS]+=out['ch']-out['dis']+out['flex']+1j*(TASK_TAN*out['flex']-out['q'])
    out['score']=float(np.sum(demand.real*out['f'])+1.00001*out['flex'].sum()+.002*out['g'].sum()-.006*(out['ch']+out['dis']).sum()-.0003*abs(out['q']).sum()+reserve*out['soc'][-1].sum());return out


@dataclass(frozen=True)
class Rating:
    power: float=1.
    energy: float=3.
    inverter: float=1.2
    reserve: float=.05
    def __post_init__(self):
        if not np.isfinite([self.power,self.energy,self.inverter,self.reserve]).all() or min(self.power,self.energy,self.inverter,self.reserve)<0 or self.power>self.inverter or self.reserve>=ETA:
            raise ValueError('invalid rating')


def certify(plan,tops,ambient,state,soc,rating):
    state=state.copy(); soc=soc.copy(); rows=[]
    for t,top in enumerate(tops):
        c=circuit(top); limits=c.limit.copy(); limits[:4]=np.repeat(plan['k'][t],2)
        r,bad=check(plan['s'][t],top,limits)
        ch,dis,q= (plan[x][t] for x in ('ch','dis','q'))
        soc=soc+ETA*ch-dis/ETA
        if (bad or np.any(ch < -1e-7) or np.any(dis < -1e-7) or np.any(ch>rating.power+1e-7) or np.any(dis>rating.power+1e-7) or np.any((ch>1e-7)&(dis>1e-7)) or np.any(np.hypot(ch-dis,q)>rating.inverter+1e-7) or np.any(soc < -1e-7) or np.any(soc>rating.energy+1e-7) or np.max(abs(soc-plan['soc'][t]))>1e-7):
            raise RuntimeError('electrical or storage certificate failed')
        oil=[]; hot=[]
        for j,av in enumerate(top.transformers):
            state[j],o,h=thermal_step(state[j],max(r['current'][2*j:2*j+2]),ambient[t],av);oil.append(o);hot.append(h)
        if max(oil)>OIL_MAX+1e-7 or max(hot)>HOT_MAX+1e-7: raise RuntimeError('thermal certificate failed')
        rows.append((r,max(oil),max(hot),state.copy()))
    return rows


def decide(d,g,tops,a,state,soc,h,rating,refine=True):
    policy=Policy('a3',shift=False,reactive=rating.inverter>0)
    kw=dict(power=rating.power,energy=rating.energy,inverter=rating.inverter,reserve=rating.reserve)
    def run(d,g,tops,a,kw,anchor=None,radius=.16):
        p=make_plan(d,g,tops,a,state,soc,np.zeros(2),h,policy,anchors=anchor,radius=radius,**kw)
        return p,certify(p,tops,a,state,soc,rating)
    try:
        p,c=run(d,g,tops,a,kw); status='base'
    except RuntimeError:
        # Preserve SOC; no battery movement or reactive support in fallback.
        p,c=run(d[:1],g[:1],tops[:1],a[:1],dict(kw,power=0.,inverter=0.));return p,c,'fallback'
    if refine:
        try:
            n,nc=run(d,g,tops,a,kw,p['s'],.025)
            if n['score']>p['score']+1e-7:p,c,status=n,nc,'refined'
        except RuntimeError: status='refinement_rejected'
    return p,c,status


def replay(weather,event,rating=Rating(),hours=48,horizon=3,seed=6707,refine=True,start=0):
    if not isinstance(horizon,int) or not 1<=horizon<=24:raise ValueError('horizon must be 1..24')
    d,g,tops,a,state=inputs(weather,event,seed=seed,hours=hours+start);soc=np.zeros(2);rows=[]
    for h in range(start,start+hours):
        end=min(h+horizon,start+hours);df,gf,tf,af=forecast(d,g,tops,a,h,end)
        p,c,status=decide(df,gf,tf,af,state,soc,h,rating,refine);r,o,hot,state=c[0];soc=p['soc'][0].copy()
        fixed=solve(p['s'][0],tops[h],'fixed');assert fixed['ok']
        row=dict(hour=h,weather=weather,event=event,seed=seed,power=rating.power,energy=rating.energy,inverter=rating.inverter,ens=float(d[h].real@(1-p['f'][0])),charge=float(p['ch'][0].sum()),discharge=float(p['dis'][0].sum()),soc=float(soc.sum()),renew_used=float(p['g'][0].sum()),oil=o,hot=hot,status=status,balance=float(r['balance']),solver_difference=float(max(abs(r['v']-fixed['v']))))
        for j in range(14):row[f'p{j+1}']=p['s'][0,j].real;row[f'q{j+1}']=p['s'][0,j].imag
        for j in range(2):
            for name in ('ch','dis','q','soc','k'):row[f'{name}{j+1}']=p[name][0,j]
        rows.append(row)
    return rows
