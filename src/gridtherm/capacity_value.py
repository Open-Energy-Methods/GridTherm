"""Synthetic risk-equivalent demand and ideal local firm supply; not accredited capacity."""
from pathlib import Path
import argparse,time
import numpy as np
import pandas as pd
from . import reliability as r
GRID=np.array([0.,.25,.5,1.,2.,3.,4.])
CONTRASTS={'thermal':(2,3),'storage':(1,3),'combined':(0,4)}
METRICS=('eens','lole')
FIELDS=('eens','lole','base_ens','task_ens','violations','max_hot','max_oil','balance_error')

def modified_trajectory(rep,detached=False,failure_factor=1.,repair_factor=1.,hours=r.HOURS,warm=r.WARM):
    if min(failure_factor,repair_factor)<=0:raise ValueError('positive rate multipliers required')
    amb,load,top,w,d,hod=r.trajectory(rep,'shared_weather',hours,warm)
    rng=np.random.default_rng(np.random.SeedSequence([r.SEED,rep]));n=hours+warm
    uw=rng.random((n,4));ua=rng.random((n,3))
    driver=r.markov_weather(uw[:,1]) if detached else w
    ps=np.array([[r.ct_transition(r.LAM[k,j]*failure_factor,r.MU[k,j]*repair_factor) for j in range(3)] for k in range(2)])
    d=r.availability(ua,np.tile(driver[:,None],(1,3)),ps)
    top=(1-d[:,0])+2*(1-d[:,1])+4*(1-d[:,2])
    return amb,load,top.astype(np.int64),w,d,hod

def evaluate(tr,mat,policy,delta=0.,firm=0.):
    """Total MW split evenly across zones. Firm supply offsets base load even when disconnected."""
    if min(delta,firm)<0:raise ValueError('nonnegative additions required')
    amb,load,top,w,d,hod=tr
    st,_,_=r.simulate(amb,np.maximum(0.,load+(delta-firm)/2.),top,hod,*mat,policy,r.WARM,False)
    return dict(eens=st[0]+st[1],base_ens=st[0],task_ens=st[1],lole=st[2],violations=st[8],max_hot=st[9],max_oil=st[10],balance_error=st[14])

def first_crossing(x,y,target,increasing=True):
    x=np.asarray(x);y=np.asarray(y);z=(1 if increasing else -1)*(y-target)
    if z[0]>=0:return 0.
    for i in range(1,len(x)):
        if z[i]>=0:return float(x[i-1]+(x[i]-x[i-1])*(-z[i-1])/(z[i]-z[i-1]))
    return np.nan

def capacity_summary(df,nboot=1000):
    rows=[];curves=[];rng=np.random.default_rng(641)
    for (mode,contrast,kind),g in df.groupby(['mode','contrast','kind']):
        for metric in METRICS:
            y=g.pivot(index='year',columns='mw',values=metric).sort_index(axis=1)
            targets=g.groupby('year')['target_'+metric].first().reindex(y.index).to_numpy();x=y.columns.to_numpy();a=y.to_numpy();m=a.mean(0);target=targets.mean();inc=kind=='elcc'
            root=first_crossing(x,m,target,inc);boots=[]
            for _ in range(nboot):
                idx=rng.integers(0,len(a),len(a));boots.append(first_crossing(x,a[idx].mean(0),targets[idx].mean(),inc))
            b=np.array(boots);valid=b[np.isfinite(b)];lo,hi=np.quantile(valid,[.025,.975]) if len(valid) else (np.nan,np.nan)
            for j,mw in enumerate(x):
                avg,l,u,_=r.ci(a[:,j]-targets);curves.append(dict(mode=mode,contrast=contrast,kind=kind,metric=metric,mw=mw,mean=m[j],target=target,paired_difference=avg,lo=l,hi=u))
            rows.append(dict(mode=mode,contrast=contrast,kind=kind,metric=metric,years=len(a),estimate_mw=root,bootstrap_lo=lo,bootstrap_hi=hi,bootstrap_bracket_fraction=len(valid)/nboot,nonmonotone_steps=int(np.sum((1 if inc else -1)*np.diff(m)<-1e-8)),target=target,grid_max=x[-1]))
    return pd.DataFrame(rows),pd.DataFrame(curves)

def run(years=24,weather_years=128,out='results/v064'):
    if not 2<=years<=128 or not 2<=weather_years<=128:raise ValueError('years must be 2..128')
    out=Path(out);out.mkdir(parents=True,exist_ok=True);mat=r.matrices();start=time.monotonic();cap=[];weather=[];sens=[]
    old=pd.read_csv('results/v063/annual.csv').set_index(['year','mode','policy'])
    def baseline(rep,mode,p):return old.loc[(rep,mode,r.POLICIES[p])].to_dict()
    for rep in range(max(years,weather_years)):
        if rep<weather_years:
            tr=modified_trajectory(rep,True);row=evaluate(tr,mat,4);weather.append(dict(year=rep,mode='shared_detached',**row,double_down=np.mean(tr[4][r.WARM:,0]*tr[4][r.WARM:,1]),down_stress=np.mean((tr[4][r.WARM:,:2].sum(1)>0)*tr[3][r.WARM:])))
            for mode in r.MODES:
                x=baseline(rep,mode,4);weather.append(dict(year=rep,mode=mode,**{k:x[k] for k in FIELDS}))
        if rep<years:
            for mode in ('matched_constant','shared_weather'):
                tr=r.trajectory(rep,mode);cache={}
                def calc(p,delta,firm):
                    key=(p,delta,firm)
                    if key not in cache:cache[key]=evaluate(tr,mat,p,delta,firm) if delta or firm else baseline(rep,mode,p)
                    return cache[key]
                for name,(ref,resource) in CONTRASTS.items():
                    for kind in ('elcc','firm_equivalent'):
                        target=calc(ref if kind=='elcc' else resource,0.,0.)
                        for mw in GRID:
                            row=calc(resource,float(mw),0.) if kind=='elcc' else calc(ref,0.,float(mw))
                            cap.append(dict(year=rep,mode=mode,contrast=name,kind=kind,mw=mw,**{k:row[k] for k in FIELDS},**{'target_'+k:target[k] for k in METRICS}))
            for f,m in ((.5,1.),(2.,1.),(1.,.5),(1.,2.)):
                tr=modified_trajectory(rep,False,f,m);sens.append(dict(year=rep,failure_factor=f,repair_factor=m,**evaluate(tr,mat,4)))
            x=baseline(rep,'shared_weather',4);sens.append(dict(year=rep,failure_factor=1.,repair_factor=1.,**{k:x[k] for k in FIELDS}))
        if (rep+1)%4==0 or rep+1==max(years,weather_years):
            for n,data in [('capacity_annual',cap),('weather_annual',weather),('rate_annual',sens)]:pd.DataFrame(data).to_csv(out/(n+'.csv'),index=False)
            print('rep',rep+1,'elapsed',round(time.monotonic()-start,1),flush=True)
    summarize(out)

def summarize(out):
    out=Path(out);a=pd.read_csv(out/'capacity_annual.csv');s,c=capacity_summary(a);s.to_csv(out/'capacity_summary.csv',index=False);c.to_csv(out/'capacity_curves.csv',index=False)
    w=pd.read_csv(out/'weather_annual.csv');rows=[]
    for metric in METRICS:
        p=w.pivot(index='year',columns='mode',values=metric)
        for x,y in [('independent_weather','matched_constant'),('shared_detached','independent_weather'),('shared_weather','shared_detached'),('shared_weather','matched_constant')]:
            m,l,u,_=r.ci(p[x]-p[y]);rows.append(dict(metric=metric,comparison=x+' - '+y,mean=m,lo=l,hi=u,years=len(p),case_mean=p[x].mean(),reference_mean=p[y].mean()))
    pd.DataFrame(rows).to_csv(out/'weather_decomposition.csv',index=False)
    rates=pd.read_csv(out/'rate_annual.csv');rows=[]
    for metric in METRICS:
        base=rates[(rates.failure_factor==1)&(rates.repair_factor==1)].set_index('year')[metric]
        for (f,m),g in rates.groupby(['failure_factor','repair_factor']):
            val=g.set_index('year')[metric];avg,l,u,_=r.ci(val-base);rows.append(dict(metric=metric,failure_factor=f,repair_factor=m,mean=val.mean(),paired_difference=avg,lo=l,hi=u,years=len(val)))
    pd.DataFrame(rows).to_csv(out/'rate_sensitivity.csv',index=False)
    print(s.to_string(index=False));print(pd.read_csv(out/'weather_decomposition.csv').to_string(index=False));print(pd.read_csv(out/'rate_sensitivity.csv').to_string(index=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--years',type=int,default=24);ap.add_argument('--weather-years',type=int,default=128);ap.add_argument('--out',default='results/v064');ap.add_argument('--summarize',action='store_true');args=ap.parse_args()
    if args.summarize:summarize(args.out)
    else:run(args.years,args.weather_years,args.out)
