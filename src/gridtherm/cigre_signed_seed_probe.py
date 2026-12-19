"""Diagnostic for zero-load seed rejection in signed allocation.
Not used in the frozen annual ensemble: a bounded scan finds feasible seeds,
then retains only nonlinear-checked load increments. No global proof.
"""
from .cigre_reliability_refine import *

@njit(cache=True)
def recover_seed(load,inj,z,c,w,off,lim,con):
    f,served,k,mn,mx,ok=ranked_allocate(load,inj,z,c,w,off,lim,con)
    if ok:return f,served,k,mn,mx,ok
    # Search high-to-low. No assumption that the whole signed ray is feasible.
    for i in range(63,0,-1):
        x=i/64.;candidate=load*x;good,kk,mm,xx,v=flow(candidate+inj,z,c,w,off,lim,con)
        if good:
            served=candidate;k=kk;mn=mm;mx=xx
            score=np.full(14,1e9)
            for b in range(14):
                if load[b].real>1e-9:score[b]=np.max(np.abs(z[:,b]*load[b]/load[b].real))
            for b in np.argsort(score):served,k,mn,mx=fill_bus(served,load,inj,z,c,w,off,lim,con,b,k,mn,mx)
            return served.real.sum()/load.real.sum(),served,k,mn,mx,True
    return f,served,k,mn,mx,False

def probe():
    rows=[]
    for code in (0,1,2,4,8):
        _,Z,C,w,off,lim,co,av=matrices(np.array([code]));args=(Z[0],C[0],w[0],off[0],lim[0],co[0]);top=topology(code)
        for scale in (.7,1.,1.1,1.3):
            for gen in (.5,1.,1.5):
                d=DEMAND*scale*co[0];inj=-(PV+WIND).astype(complex)*co[0]*gen;old=ranked_allocate(d,inj,*args);new=recover_seed(d,inj,*args);error=np.nan
                if new[-1]:
                    v=solve(new[1]+inj,top);assert v['ok'] and np.all(v['vm'][circuit(top).ids]>=VMIN-1e-7) and np.all(v['vm'][circuit(top).ids]<=VMAX+1e-7) and np.all(v['current']<=lim[0]+1e-7);error=max(abs(v['current']-new[2]))
                rows.append(dict(code=code,load_scale=scale,gen_scale=gen,original_ok=old[-1],recovered_ok=new[-1],original_served=old[1].real.sum() if old[-1] else np.nan,recovered_served=new[1].real.sum() if new[-1] else np.nan,max_current_error=error))
    return pd.DataFrame(rows)
if __name__=='__main__':
    x=probe();x.to_csv('results/v069/signed_seed_probe.csv',index=False);print(x.groupby(['original_ok','recovered_ok']).size())
