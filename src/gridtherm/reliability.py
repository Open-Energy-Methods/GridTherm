"""Synthetic chronological reliability with matched outage marginals and causal AC-certified dispatch."""
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from numba import njit
from .ac_dispatch import circuit, coefficients
from .network_dispatch import PF,RATED_MVA,K_MAX,BPOWER,BENERGY,ETA,HOT_MAX,OIL_MAX,BASE
from .network_ac_screen import VMIN,VMAX,TIE_I_MAX
HOURS=8760; WARM=720; SEED=630126
WEATHER=np.array([[1-1/216,1/216],[1/24,1-1/24]])
LAM=np.array([[.00025,.00025,.00015],[.005,.005,.004]])
MU=np.array([[.125,.125,.25],[.04,.04,.08]])
POLICIES=('static','thermal','static_storage','thermal_storage','thermal_storage_shift')
MODES=('matched_constant','independent_weather','shared_weather')
C=(1-1j*np.tan(np.arccos(PF)))/RATED_MVA
AO,AG=np.exp(-60*BASE.rates()[:2]); R=.10

def ct_transition(lam,mu,dt=1.):
    if min(lam,mu,dt)<0:raise ValueError('negative rate or duration')
    if lam+mu==0:return np.eye(2)
    m=-np.expm1(-(lam+mu)*dt);a=lam/(lam+mu)*m;b=mu/(lam+mu)*m
    return np.array([[1-a,a],[b,1-b]])

def stationary(P):
    n=len(P);a=P.T-np.eye(n);a[-1]=1.;b=np.zeros(n);b[-1]=1.;return np.linalg.solve(a,b)

def asset_transitions():return np.array([[ct_transition(LAM[w,j],MU[w,j]) for j in range(3)] for w in range(2)])

def joint_matrix(indices=(0,1,2)):
    ps=asset_transitions();states=list(product((0,1),repeat=1+len(indices)));P=np.empty((len(states),len(states)))
    for i,x in enumerate(states):
        for j,y in enumerate(states):P[i,j]=WEATHER[x[0],y[0]]*np.prod([ps[x[0],k,x[l+1],y[l+1]] for l,k in enumerate(indices)])
    return np.array(states),P

def matched_transitions():
    out=[];marg=[];ps=asset_transitions()
    for j in range(3):
        states,P=joint_matrix((j,));pi=stationary(P);u=pi@states[:,1];f=sum(pi[i]*ps[w,j,0,1] for i,(w,d) in enumerate(states) if d==0);a=f/(1-u);b=f/u;out.append([[1-a,a],[b,1-b]]);marg.append([u,f])
    return np.array(out),np.array(marg)

@njit(cache=True)
def markov_weather(u):
    w=np.empty(len(u),np.int8);w[0]=int(u[0]<.1)
    for i in range(1,len(u)):w[i]=int(u[i]<(23/24 if w[i-1] else 1/216))
    return w

@njit(cache=True)
def availability(u,w,ps):
    d=np.zeros((len(u),3),np.int8)
    for h in range(1,len(u)):
        for j in range(3):d[h,j]=int(u[h,j]<ps[w[h-1,j],j,d[h-1,j],1])
    return d

def trajectory(rep,mode,hours=HOURS,warm=WARM,seed=SEED):
    rng=np.random.default_rng(np.random.SeedSequence([seed,rep]));n=hours+warm;h=np.arange(-warm,hours);hod=h%24
    uw=rng.random((n,4));ua=rng.random((n,3));err=rng.normal(size=(n,3));w=markov_weather(uw[:,0]);ps=asset_transitions()
    if mode=='matched_constant':ps=np.tile(matched_transitions()[0][None],(2,1,1,1));drivers=np.zeros((n,3),np.int8)
    elif mode=='independent_weather':drivers=np.column_stack([markov_weather(uw[:,j+1]) for j in range(3)])
    elif mode=='shared_weather':drivers=np.tile(w[:,None],(1,3))
    else:raise ValueError(mode)
    d=availability(ua,drivers,ps);season=np.cos(2*np.pi*(h-24*200)/HOURS)
    ambient=13+16*season+4*np.cos(2*np.pi*(hod-15)/24)+w*np.where(season<0,-5.,5.)+.8*err[:,0]
    base=5.1+2.1*np.exp(-((hod-8)/2.8)**2)+4.3*np.exp(-((hod-18)/3.7)**2)+.065*np.maximum(15-ambient,0)+.085*np.maximum(ambient-23,0)+.65*w
    load=np.maximum(0,np.column_stack([base,base*.86+.6])+.25*err[:,1:]);topo=(1-d[:,0])+2*(1-d[:,1])+4*(1-d[:,2]);return ambient,load,topo.astype(np.int64),w,d,hod

def matrices():
    conn=[];rows=[];z=[];hh=[]
    for i in range(8):
        av=[bool(i&1),bool(i&2)];tie=bool(i&4);co,A,L,I,T,_=coefficients(av,tie,R);_,Z,H=circuit(*av,tie);conn.append(co);rows.append(np.vstack([A,L,I[:2],T]));z.append(Z);hh.append(H)
    return np.array(conn),np.array(rows),np.array(z),np.array(hh)

@njit(cache=True)
def heat(k,amb,on):
    if not on:return amb,0.
    return amb+1.08*60*((1+8.67*k*k)/9.67)**.8,1.10*1.1*16.4*k**1.6

@njit(cache=True)
def cap(o,g,amb,on,dynamic):
    if not on:return 0.
    low=0.;high=K_MAX if dynamic else 1.
    for i in range(14):
        mid=(low+high)/2;eo,eg=heat(mid,amb,on);op=AO*o+(1-AO)*eo;gp=AG*g+(1-AG)*eg
        if max(o,op)<=OIL_MAX and max(o,op)+max(g,gp)<=HOT_MAX:low=mid
        else:high=mid
    return low

@njit(cache=True)
def allocate(p,request,A,b):
    frac=1.
    for j in range(len(b)):
        slope=A[j,0]*request[0]+A[j,1]*request[1]
        if slope>1e-12:frac=min(frac,max(0.,(b[j]-A[j,0]*p[0]-A[j,1]*p[1])/slope))
    x=request*max(0.,min(1.,frac));p+=x
    first=0 if request[0]-x[0]>=request[1]-x[1] else 1
    for k in (first,1-first):
        extra=request[k]-x[k]
        for j in range(len(b)):
            if A[j,k]>1e-12:extra=min(extra,max(0.,(b[j]-A[j,0]*p[0]-A[j,1]*p[1])/A[j,k]))
        p[k]+=extra;x[k]+=extra
    return x

@njit(cache=True)
def ac_current(p,Z,H):
    v=np.ones(2,np.complex128);q=p*C
    for i in range(80):
        j=q/np.conj(v);new=1-Z@j;err=max(abs(new[0]-v[0]),abs(new[1]-v[1]));v=new
        if err<1e-12:break
    currents=np.abs(H@(q/np.conj(v)));res=max(np.abs(v-1+Z@(q/np.conj(v))))
    return currents,np.abs(v),res

@njit(cache=True)
def simulate(amb,load,topo,hod,conn,rows,Z,H,policy,warm,trace=False):
    n=len(amb);dynamic=policy in (1,3,4);storage=policy>=2;shift=policy==4
    o=np.full(2,amb[0]+heat(.55,0.,True)[0]);g=np.full(2,heat(.55,0.,True)[1]);actual_o=o.copy();actual_g=g.copy();soc=np.full(2,4. if storage else 0.);remaining=np.full(2,5.);event_len=0;event_ens=0.;events=[]
    stat=np.zeros(18);stat[11]=1.;stat[13]=-1.;tr=np.zeros((n if trace else 0,11))
    for h in range(n):
        if h==warm:stat[15]=soc.sum()
        if hod[h]==0:remaining[:]=5.
        top=topo[h];co=conn[top];A=rows[top];on=np.array([bool(top&1),bool(top&2)]);kc=np.array([cap(o[j],g[j],amb[h],on[j],dynamic) for j in range(2)])
        b=np.array([R*(1-R),R*(1-R),1-VMIN,1-VMIN,kc[0],kc[1],TIE_I_MAX,TIE_I_MAX,TIE_I_MAX,TIE_I_MAX]);p=np.zeros(2);d=load[h];grid=allocate(p,d*co,A,b);unserved=d-grid;dis=np.zeros(2);ch=np.zeros(2);old=soc.copy()
        if storage:
            dis=np.minimum(np.minimum(unserved,BPOWER),soc*ETA)*co;unserved-=dis;soc-=dis/ETA
        task_req=np.zeros(2)
        if shift:
            if 8<=hod[h]<22:task_req=np.minimum(remaining,2.)
        elif 17<=hod[h]<22:task_req[:]=1.
        task_grid=allocate(p,task_req*co,A,b);task_served=task_grid.copy()
        if storage and (not shift or hod[h]>=20):
            extra=np.minimum(np.minimum(task_req-task_grid,BPOWER-dis),soc*ETA)*co;task_served+=extra;dis+=extra;soc-=extra/ETA
        remaining=np.maximum(0.,remaining-task_served)
        if storage:
            charge_req=np.minimum(BPOWER,(BENERGY-soc)/ETA)*co*(dis<1e-9);ch=allocate(p,charge_req,A,b);soc+=ch*ETA
        kbound=A[4:6]@p;cur,v,res=ac_current(p,Z[top],H[top]);bad=False;hot=-100.;oilmax=-100.
        for j in range(2):
            eo,eg=heat(kbound[j],amb[h],on[j]);o[j]=AO*o[j]+(1-AO)*eo;g[j]=AG*g[j]+(1-AG)*eg
            eo,eg=heat(cur[j],amb[h],on[j]);no=AO*actual_o[j]+(1-AO)*eo;ng=AG*actual_g[j]+(1-AG)*eg
            hot=max(hot,max(actual_o[j],no)+max(actual_g[j],ng));oilmax=max(oilmax,actual_o[j],no);actual_o[j]=no;actual_g[j]=ng
            if co[j] and (v[j]<VMIN-1e-7 or v[j]>VMAX+1e-7):bad=True
        bad=bad or res>1e-8 or cur[2]>TIE_I_MAX+1e-7 or max(cur[:2])>(K_MAX if dynamic else 1.)+1e-7 or hot>HOT_MAX+1e-7 or oilmax>OIL_MAX+1e-7 or max(A@p-b)>1e-7 or np.min(soc)<-1e-7 or np.max(soc)>BENERGY+1e-7
        ens=unserved.sum();taskloss=remaining.sum() if hod[h]==23 else 0.
        energy_error=max(np.abs(p+unserved+dis-ch-d-task_served));soc_error=max(np.abs(soc-old-ETA*ch+dis/ETA))
        if h>=warm:
            stat[0]+=ens;stat[1]+=taskloss;stat[2]+=ens>1e-7;stat[6]+=ch.sum();stat[7]+=dis.sum();stat[8]+=bad;stat[9]=max(stat[9],hot);stat[10]=max(stat[10],oilmax);stat[11]=min(stat[11],min(v));stat[12]=max(stat[12],res);stat[13]=max(stat[13],max(cur[:2]-kbound));stat[14]=max(stat[14],energy_error,soc_error);stat[17]=max(stat[17],max(ch+dis)/PF)
            if ens>1e-7:event_len+=1;event_ens+=ens
            elif event_len:
                events.append((event_len,event_ens));event_len=0;event_ens=0.
        if trace:tr[h]=np.array([p[0],p[1],ens,taskloss,hot,oilmax,soc.sum(),cur[0],cur[1],cur[2],bad])
    if event_len:events.append((event_len,event_ens))
    for dur,e in events:stat[3]+=1;stat[4]=max(stat[4],dur);stat[5]=max(stat[5],e)
    stat[16]=soc.sum();return stat,events,tr


def exact_network(mode):
    co,A,_,_=matrices();demand=np.array([8.,7.]);loss=np.zeros(8)
    for top in range(8):
        b=np.array([.09,.09,.05,.05,float(bool(top&1)),float(bool(top&2)),*([TIE_I_MAX]*4)]);p=np.zeros(2);loss[top]=demand.sum()-allocate(p,demand*co[top],A[top],b).sum()
    if mode=='shared_weather':states,P=joint_matrix();top=(1-states[:,1])+2*(1-states[:,2])+4*(1-states[:,3]);pi=stationary(P)
    elif mode=='independent_weather':
        st=[joint_matrix((j,)) for j in range(3)];P=np.kron(np.kron(st[0][1],st[1][1]),st[2][1]);states=np.array(list(product(range(4),repeat=3)));down=np.column_stack([st[j][0][states[:,j],1] for j in range(3)]);top=(1-down[:,0])+2*(1-down[:,1])+4*(1-down[:,2]);pi=stationary(P)
    else:
        M,_=matched_transitions();states=np.array(list(product((0,1),repeat=3)));P=np.array([[np.prod([M[k,x[k],y[k]] for k in range(3)]) for y in states] for x in states]);top=(1-states[:,0])+2*(1-states[:,1])+4*(1-states[:,2]);pi=stationary(P)
    fail=loss[top]>1e-7;return dict(eens=HOURS*(pi@loss[top]),lole=HOURS*(pi@fail),event_starts=HOURS*np.sum(pi[~fail,None]*P[np.ix_(~fail,fail)]),loss_by_topology=loss)

def ci(x):
    x=np.asarray(x);mean=x.mean();half=student_t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return mean,mean-half,mean+half,half
COLS=['base_ens','task_ens','lole','events','max_event_h','max_event_mwh','charge','discharge','violations','max_hot','max_oil','min_v','ac_residual','current_bound_error','balance_error','initial_soc','final_soc','max_inverter']

def main():
    import argparse,time
    ap=argparse.ArgumentParser();ap.add_argument('--years',type=int,default=128);ap.add_argument('--out',default='results/v063');args=ap.parse_args();
    if args.years<2:ap.error('at least two years required for confidence intervals')
    out=Path(args.out);out.mkdir(exist_ok=True,parents=True);mat=matrices();annual=[];events=[];exact=[];avail=[];start=time.monotonic();refs={m:exact_network(m) for m in MODES}
    for rep in range(args.years):
        for mode in MODES:
            amb,load,top,w,d,hod=trajectory(rep,mode);sl=slice(WARM,None);ds=d[sl];loss=refs[mode]['loss_by_topology'];miss=loss[top[sl]];bad=miss>1e-7;exact.append(dict(year=rep,mode=mode,eens=miss.sum(),lole=bad.sum(),event_starts=np.sum(bad & ~np.r_[loss[top[WARM-1]]>1e-7,bad[:-1]])))
            avail.append(dict(year=rep,mode=mode,stress=w[sl].mean(),down_T1=ds[:,0].mean(),down_T2=ds[:,1].mean(),down_tie=ds[:,2].mean(),double_down=np.mean(ds[:,0]*ds[:,1]),outage_stress=np.mean((ds[:,:2].sum(1)>0)*w[sl])))
            for i,policy in enumerate(POLICIES):
                st,ev,tr=simulate(amb,load,top,hod,*mat,i,WARM,rep==0 and mode=='shared_weather' and i==4);annual.append(dict(year=rep,mode=mode,policy=policy,**dict(zip(COLS,st)),eens=st[0]+st[1]));events.extend(dict(year=rep,mode=mode,policy=policy,duration_h=a,severity_mwh=b) for a,b in ev)
                if len(tr):pd.DataFrame(tr[WARM:],columns=['p_A','p_B','base_ens','task_ens','hot','oil','soc','k_A','k_B','tie_k','bad']).assign(hour=np.arange(HOURS),ambient=amb[sl],topology=top[sl],demand_A=load[sl,0],demand_B=load[sl,1]).to_csv(out/'example_trace.csv',index=False)
        if (rep+1)%8==0:print('years',rep+1,'elapsed',round(time.monotonic()-start,1),flush=True)
    a=pd.DataFrame(annual);ev=pd.DataFrame(events);v=pd.DataFrame(avail);ex=pd.DataFrame(exact);summary=[];paired=[];conv=[];bench=[]
    for (mode,policy),g in a.groupby(['mode','policy']):
        m,l,u,half=ci(g.eens);lm,ll,lu,_=ci(g.lole);summary.append(dict(mode=mode,policy=policy,years=len(g),eens=m,eens_lo=l,eens_hi=u,lole=lm,lole_lo=ll,lole_hi=lu,base_ens=g.base_ens.mean(),task_ens=g.task_ens.mean(),annual_events=g.events.mean(),annual_max_duration=g.max_event_h.mean(),p95_annual_ens=g.eens.quantile(.95),violations=g.violations.sum(),max_hot=g.max_hot.max(),max_oil=g.max_oil.max(),min_v=g.min_v.min(),max_balance_error=g.balance_error.max(),max_ac_residual=g.ac_residual.max(),max_current_bound_error=g.current_bound_error.max(),max_inverter=g.max_inverter.max(),mean_soc_change=(g.final_soc-g.initial_soc).mean()))
        base=a[(a['mode']==mode)&(a.policy=='static')].set_index('year').eens;delta=base-g.set_index('year').eens;dm,dl,du,_=ci(delta);paired.append(dict(mode=mode,policy=policy,mean_ens_reduction=dm,lo=dl,hi=du))
        for k in [16,32,64,128,256,512]:
            if k<=len(g):m,l,u,half=ci(g.eens.iloc[:k]);conv.append(dict(mode=mode,policy=policy,years=k,mean=m,lo=l,hi=u,relative_halfwidth=half/max(m,1e-12)))
    for mode,g in ex.groupby('mode'):
        for key in ('eens','lole','event_starts'):
            m,l,u,half=ci(g[key]);bench.append(dict(mode=mode,metric=key,exact=refs[mode][key],mc=m,lo=l,hi=u))
    for name,df in [('annual',a),('events',ev),('availability',v),('exact_annual',ex),('summary',pd.DataFrame(summary)),('paired',pd.DataFrame(paired)),('convergence',pd.DataFrame(conv)),('exact_benchmark',pd.DataFrame(bench))]:df.to_csv(out/(name+'.csv'),index=False,float_format='%.10g')
    _,marg=matched_transitions();states,P=joint_matrix();pi=stationary(P);meta=dict(seed=SEED,warmup=WARM,years=args.years,weather_transition=WEATHER.tolist(),failure_rates=LAM.tolist(),repair_rates=MU.tolist(),matched_down_and_entry=marg.tolist(),shared_exact_double_down=float(pi@(states[:,1]*states[:,2])),independent_exact_double_down=float(marg[0,0]*marg[1,0]),hours=int(len(a)*HOURS),violations=int(a.violations.sum()));(out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n');print(pd.DataFrame(summary).to_string(index=False));print(pd.DataFrame(bench).to_string(index=False));print(meta)
if __name__=='__main__':main()
