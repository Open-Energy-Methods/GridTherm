"""Six-hour perfect-information block planning with certified AC and thermal bounds.
Uses no-load LP seed, then operating-point-centred LP refinement. No forecasting claim.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.optimize import linprog
from .cigre_mv import circuit,bounds,check,VMIN,BASE_MVA,COS
from .cigre_opf import center,centered_bounds,COS as CCOS
from .cigre_study import thermal_step,RADIUS
from .network_dispatch import LP,BASE,KNOTS,steady_rises,secants,K_MAX,HOT_MAX,OIL_MAX


def plan(demands,tops,ambient,state,anchors=None,radius=.025):
    N=len(tops);lp=LP();fids=[];tids=[];k=lp.var((N,2),hi=np.array([t.transformers for t in tops])*K_MAX,cost=1e-6)
    ro=lp.var((N,2),cost=1e-7);rg=lp.var((N,2),cost=1e-7)
    oil=lp.var((4*N+1,2),lo=-100.,hi=OIL_MAX-1e-4);grad=lp.var((4*N+1,2),hi=150.)
    mo,bo=secants(1.08*steady_rises(KNOTS)[0]);mg,bg=secants(1.10*steady_rises(KNOTS)[1]);ao,ag=np.exp(-15*BASE.rates()[:2])
    for i in range(2):
        lp.row([(oil[0,i],1.)],state[i,0],True);lp.row([(grad[0,i],1.)],state[i,1],True)
    for t,(d,top) in enumerate(zip(demands,tops)):
        c=circuit(top);n=len(c.ids);lim=c.limit.copy();lim[:4]=0.;idx=c.ids-1
        if anchors is None:
            x=lp.var((14,),hi=np.isin(np.arange(14),idx),cost=-d.real);fids.append(x);tids.append(None)
            A,b,_=bounds(d,top,RADIUS,lim);ids=x;cos=COS
        elif n:
            base=anchors[t][idx];x=lp.var((n,),lo=-base,hi=1-base,cost=-d.real[idx]);u=lp.var((n,),hi=1.,cost=1e-8);fids.append(x);tids.append(u)
            A,b=centered_bounds(center(d,top,anchors[t]),radius,lim);ids=np.r_[x,u];cos=CCOS
        else:
            fids.append(np.array([],int));tids.append(None);A=np.zeros((0,0));b=[];ids=[];cos=CCOS
        # no-load: 32 contiguous 34-current rows at end; centered: interleaved
        # n voltage rows + 34 current rows in the last 32 angle blocks.
        first=len(A)-(32*34 if anchors is None else 32*(n+34));stride=34 if anchors is None else n+34
        for j,(row,rhs) in enumerate(zip(A,b)):
            terms=[(int(i),float(v)) for i,v in zip(ids,row) if abs(v)>1e-15]
            if j>=first:
                m=(j-first)%stride-(0 if anchors is None else n)
                if 0<=m<4:terms.append((int(k[t,m//2]),-cos))
            lp.row(terms,rhs)
        for i,av in enumerate(top.transformers):
            if av:
                for m,b0 in zip(mo,bo):lp.row([(k[t,i],m),(ro[t,i],-1.)],-b0)
                for m,b0 in zip(mg,bg):lp.row([(k[t,i],m),(rg[t,i],-1.)],-b0)
            else:
                lp.row([(ro[t,i],1.)],0.,True);lp.row([(rg[t,i],1.)],0.,True)
            for j in range(4*t,4*t+4):
                lp.row([(oil[j+1,i],1.),(oil[j,i],-ao),(ro[t,i],-(1-ao))],(1-ao)*ambient[t],True)
                lp.row([(grad[j+1,i],1.),(grad[j,i],-ag),(rg[t,i],-(1-ag))],0.,True)
                for a in (j,j+1):
                    for b0 in (j,j+1):lp.row([(oil[a,i],1.),(grad[b0,i],1.)],HOT_MAX-1e-4)
    sol=lp.solve();fractions=[]
    for t,top in enumerate(tops):
        if anchors is None:f=sol[fids[t]].copy()
        else:
            f=anchors[t].copy();f[circuit(top).ids-1]+=sol[fids[t]]
        fractions.append(np.clip(f,0.,1.))
    return np.array(fractions),sol[k]


def replay_plan(demands,tops,ambient,state,f,k):
    state=state.copy();rows=[]
    for t,(d,top) in enumerate(zip(demands,tops)):
        c=circuit(top);lim=c.limit.copy();lim[:4]=np.repeat(k[t],2);r,bad=check(d*f[t],top,lim);o=[];h=[]
        for i,av in enumerate(top.transformers):
            state[i],a,b=thermal_step(state[i],max(r['current'][2*i:2*i+2]),ambient[t],av);o.append(a);h.append(b)
        if bad or max(o)>OIL_MAX+1e-7 or max(h)>HOT_MAX+1e-7:raise RuntimeError('horizon replay failed')
        rows.append((r,max(o),max(h)))
    return state,rows


def optimise(demands,tops,ambient,state,refine=True):
    f,k=plan(demands,tops,ambient,state);replay_plan(demands,tops,ambient,state,f,k)
    base=float(np.sum(demands.real*f));attempts=0;accepted=0
    if refine:
        for _ in range(2):
            best=f;bk=k;score=float(np.sum(demands.real*f));old=score
            for radius in (.008,.025,.065):
                attempts+=1
                try:g,j=plan(demands,tops,ambient,state,f,radius)
                except RuntimeError:continue
                value=float(np.sum(demands.real*g))
                if value>score+1e-7:
                    replay_plan(demands,tops,ambient,state,g,j);best,bk,score=g,j,value
            if score<=old+1e-7:break
            f,k=best,bk;accepted+=1
    return f,k,dict(seed_served=base,attempts=attempts,accepted=accepted)
