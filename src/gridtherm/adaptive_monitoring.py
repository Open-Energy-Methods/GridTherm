"""Sequential conditional monitoring replay; hypothetical force thresholds and costs."""
from pathlib import Path
import numpy as np
import pandas as pd
from .data import load
from .reduction import design, fit_force
from .decision_value import preupdate, schedule, THRESHOLDS, RATIOS

COSTS=(0., .05, .1, .25, .5, 1.)
EDGES=np.array([6,24,72,168,336])
# name, fixed cadence (-1=adaptive), minimum age, maximum age, risk trigger
POLICIES=[(f'fixed_{c}',c,0,0,0.) for c in (0,1,6,24,72,168)]+[(f'adapt_{lo}_{hi}_{r:g}',-1,lo,hi,r) for lo,hi in ((6,72),(6,168),(24,168),(24,336)) for r in (.25,.60,.90)]

class ResidualCDF:
    def __init__(self,residual,age,shrink=30.):
        residual=np.asarray(residual);age=np.asarray(age);ok=np.isfinite(residual)&(age>=0)
        self.pool=np.sort(residual[ok]);self.groups=[np.sort(residual[ok&(np.digitize(age,EDGES)==b)]) for b in range(6)];self.shrink=shrink
        if not len(self.pool):raise ValueError('empty calibration')
    def prob(self,q,age):
        q=np.asarray(q);age=np.broadcast_to(age,q.shape);pooled=(np.searchsorted(self.pool,q,side='left')+.5)/(len(self.pool)+1);p=pooled.copy();bins=np.digitize(age,EDGES)
        for b,g in enumerate(self.groups):
            m=bins==b
            if len(g):p[m]=(np.searchsorted(g,q[m],side='left')+self.shrink*pooled[m])/(len(g)+self.shrink)
        return p,pooled
    def scalar(self,q,age):
        p=(self.pool.searchsorted(q,side='left')+.5)/(len(self.pool)+1);g=self.groups[EDGES.searchsorted(age,side='right')]
        return (g.searchsorted(q,side='left')+self.shrink*p)/(len(g)+self.shrink) if len(g) else p

def acquire(policy,h,age,p,ratio):
    _,c,lo,hi,r=policy
    if c>=0:return c>0 and h%c==0
    risk=min(ratio*p,1-p)/(ratio/(1+ratio))
    return age>=hi or (age>=lo and risk>=r)

def replay(h,y,baseline,policy,cdf,threshold,ratio,initial):
    """Predict and choose acquisition before observing y[t]; update only if purchased and finite."""
    h=np.asarray(h);y=np.asarray(y);baseline=np.asarray(baseline)
    if len(h)!=len(y) or len(h)!=len(baseline) or np.any(np.diff(h)<=0):raise ValueError('invalid timeline')
    if len(h) and h[0]<=initial[0]:raise ValueError('initial must precede replay')
    last,delta=initial;pred=np.empty(len(h));age=np.empty(len(h));attempt=np.zeros(len(h),bool);success=attempt.copy()
    for i,t in enumerate(h):
        pred[i]=baseline[i]+delta;age[i]=t-last
        p=cdf.scalar(threshold-pred[i],age[i]) if policy[1]<0 else 0.
        attempt[i]=acquire(policy,t,age[i],p,ratio)
        if attempt[i] and np.isfinite(y[i]):last=t;delta=y[i]-baseline[i];success[i]=True
    return pred,age,attempt,success,(last,delta)

def train_cdf(h,y,base,train):
    k=np.flatnonzero(train&np.isfinite(y))[0];rs=[];ages=[]
    for c in (1,6,24,72,168,0):
        p,a=preupdate(h,y,base,schedule(h,c,0)&train,k);m=train&np.isfinite(y)&(np.arange(len(y))>k)
        rs.append((y-p)[m]);ages.append(a[m])
    return ResidualCDF(np.concatenate(rs),np.concatenate(ages))

def decisions(p,pool,ratio,rule):
    if rule=='age':return p>=1/(1+ratio)
    if rule=='minimax':return ratio*np.maximum(p,pool)>=1-np.minimum(p,pool)
    raise ValueError(rule)

def score(y,pred,p,pooled,attempt,success,threshold,ratio,rule,mask=None):
    if mask is None:mask=np.ones(len(y),bool)
    ok=mask&np.isfinite(y);event=y[ok]<threshold;act=decisions(p[ok],pooled[ok],ratio,rule);fp=int((act&~event).sum());fn=int((~act&event).sum())
    return dict(n=int(ok.sum()),attempts=int((attempt&mask).sum()),updates=int((success&mask).sum()),events=int(event.sum()),fp=fp,fn=fn,loss=fp+ratio*fn,sse=float(np.sum((y[ok]-pred[ok])**2)),brier_sum=float(np.sum((event-p[ok])**2)))

def run(a):
    ix=a.index;h=(ix-ix[0]).total_seconds().to_numpy()/3600;y=a.clamp_kn.to_numpy();X=design(a,'lag_two_oil',96);rows=[];blockrows=[];traces=[]
    for month in pd.period_range('2024-05','2024-12',freq='M'):
        start=month.start_time;cs=(month-1).start_time;end=(month+1).start_time;train=ix<cs;cal=(ix>=cs)&(ix<start);test=(ix>=start)&(ix<end)
        base=X@fit_force(X,y,train,'lag_two_oil');gate=train_cdf(h,y,base,train);k=np.flatnonzero(train&np.isfinite(y))[-1];initial=(h[k],y[k]-base[k])
        for threshold in THRESHOLDS:
          for ratio in RATIOS:
            for pol in POLICIES:
                cp,ca,ct,cu,state=replay(h[cal],y[cal],base[cal],pol,gate,threshold,ratio,initial)
                pc,pcpool=gate.prob(threshold-cp,ca);calibration=ResidualCDF(y[cal]-cp,ca)
                tp,ta,tt,tu,_=replay(h[test],y[test],base[test],pol,gate,threshold,ratio,state);pt,ptpool=calibration.prob(threshold-tp,ta)
                for rule in ('age','minimax'):
                    common=dict(month=str(month),threshold=threshold,ratio=ratio,policy=pol[0],family='adaptive' if pol[1]<0 else 'fixed',rule=rule)
                    for split,yy,pred,p,pool,attempt,success in [('cal',y[cal],cp,pc,pcpool,ct,cu),('test',y[test],tp,pt,ptpool,tt,tu)]:rows.append(dict(**common,split=split,**score(yy,pred,p,pool,attempt,success,threshold,ratio,rule)))
                    day=(ix[cal].day.to_numpy()-1)//7
                    for b in np.unique(day):
                        s=score(y[cal],cp,pc,pcpool,ct,cu,threshold,ratio,rule,day==b)
                        if s['n']>=24:blockrows.append(dict(**common,block=int(b),**s))
                if threshold==260 and ratio==5:traces.append(pd.DataFrame(dict(month=str(month),timestamp=ix[test],policy=pol[0],truth=y[test],prediction=tp,age_h=ta,attempt=tt,success=tu,prob=pt,pooled_prob=ptpool)))
        print('completed',month,flush=True)
    return pd.DataFrame(rows),pd.DataFrame(blockrows),pd.concat(traces,ignore_index=True)

def select(rows,blocks):
    selected=[];idcols=['policy','rule']
    for key,g in rows.groupby(['month','threshold','ratio']):
        cal=g[g.split=='cal'].copy();test=g[g.split=='test'].set_index(idcols);b=blocks[(blocks.month==key[0])&(blocks.threshold==key[1])&(blocks.ratio==key[2])].copy()
        for cost in COSTS:
            cal['objective']=(cal.loss+cost*cal.attempts)/cal.n;b['objective']=(b.loss+cost*b.attempts)/b.n
            for family in ('fixed','adaptive','all'):
                z=cal if family=='all' else cal[cal.family==family];bz=b if family=='all' else b[b.family==family]
                for criterion in ('mean','worst_block_regret'):
                    zz=z.copy();sort=['objective','attempts','policy','rule']
                    if criterion=='worst_block_regret':
                        reg=bz.assign(regret=bz.objective-bz.groupby('block').objective.transform('min')).groupby(idcols).regret.max().rename('max_regret').reset_index();zz=zz.merge(reg,on=idcols);sort=['max_regret']+sort
                    best=zz.sort_values(sort).iloc[0];t=test.loc[(best.policy,best.rule)]
                    selected.append(dict(month=key[0],threshold=key[1],ratio=key[2],cost=cost,family=family,criterion=criterion,policy=best.policy,rule=best.rule,n=t.n,attempts=t.attempts,updates=t.updates,loss=t.loss,fp=t.fp,fn=t.fn,sse=t.sse,brier_sum=t.brier_sum,total=t.loss+cost*t.attempts,cal_objective=best.objective))
    return pd.DataFrame(selected)

def aggregate(df,keys):
    s=df.groupby(keys,as_index=False)[['n','attempts','updates','loss','fp','fn','sse','brier_sum']+(['total'] if 'total' in df else [])].sum()
    s['loss_per_hour']=s.loss/s.n;s['attempts_per_hour']=s.attempts/s.n;s['rmse']=np.sqrt(s.sse/s.n);s['brier']=s.brier_sum/s.n
    if 'total' in s:s['total_per_hour']=s.total/s.n
    return s

def main():
    out=Path('results/v051');out.mkdir(parents=True,exist_ok=True);a,_,_=load('data/raw');rows,blocks,traces=run(a);sel=select(rows,blocks)
    summary=aggregate(rows[rows.split=='test'],['threshold','ratio','policy','family','rule']);ss=aggregate(sel,['threshold','ratio','cost','family','criterion'])
    for name,d in [('folds',rows),('calibration_blocks',blocks),('traces_260_r5',traces),('selected_folds',sel),('policy_summary',summary),('selected_summary',ss)]:d.to_csv(out/(name+'.csv'),index=False)
    print(ss.query('threshold==260 and ratio==5 and cost==0.1').to_string(index=False))
if __name__=='__main__':main()
