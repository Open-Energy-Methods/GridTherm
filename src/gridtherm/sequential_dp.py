"""Finite-horizon controlled sensing on a quantised Gaussian belief model.
Research thresholds/costs only. Decision before acquisition, no physical intervention.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from .data import load
from .reduction import design,fit_force
from .adaptive_monitoring import ResidualCDF

class BeliefDP:
    def __init__(self,q,availability,ratio,step=1.,span=40.,max_age=168):
        if q<=0 or not 0<=availability<=1 or ratio<=0 or step<=0 or span<step or max_age<1:raise ValueError('invalid model')
        self.q=q;self.availability=availability;self.ratio=ratio;self.age=max_age
        self.grid=np.arange(-span,span+step/2,step);self.step=step
        sd=np.sqrt(q*np.arange(1,max_age+1))[:,None,None]
        edges=(self.grid[1:]+self.grid[:-1])/2
        cdf=ndtr((edges[None,None,:]-self.grid[None,:,None])/sd)
        self.K=np.diff(np.concatenate([np.zeros((*cdf.shape[:2],1)),cdf,np.ones((*cdf.shape[:2],1))],axis=2),axis=2)
        p=ndtr(-self.grid[None,:]/sd[:,:,0]);self.risk=np.minimum(ratio*p,1-p)
    def solve(self,horizon,cost,budget=None):
        if horizon<1 or cost<0 or (budget is not None and budget<0):raise ValueError('invalid horizon/cost/budget')
        B=1 if budget is None else budget+1
        A,G=self.risk.shape; V=np.zeros((A,G,B)); actions=np.zeros((horizon+1,A,G,B),bool)
        K=self.K.reshape(A*G,G)
        for t in range(1,horizon+1):
            skip=V[np.minimum(np.arange(A)+1,A-1)]
            reset=(K@V[0]).reshape(A,G,B)
            if budget is None:buy=cost+self.availability*reset+(1-self.availability)*skip
            else:
                buy=np.full_like(V,np.inf)
                buy[:,:,1:]=cost+self.availability*reset[:,:,:-1]+(1-self.availability)*skip[:,:,:-1]
            actions[t]=buy<skip-1e-12
            V=self.risk[:,:,None]+np.minimum(skip,buy)
        return actions,V
    def indices(self,mean,age):
        return min(max(int(age),1),self.age)-1,int(np.clip(np.rint((mean-self.grid[0])/self.step),0,len(self.grid)-1))
    def probability(self,mean,age):return ndtr(-mean/np.sqrt(self.q*min(max(age,1),self.age)))

def lag_q(h,res,mask,lag):
    s=pd.Series(res[mask],index=h[mask]);prev=s.reindex(s.index-lag).to_numpy();d=s.to_numpy()-prev;d=d[np.isfinite(d)]
    if len(d)<10:raise ValueError('too few residual pairs')
    return float(np.mean(d*d)/lag),len(d)

def replay(h,y,base,initial,threshold,model,policy,table=None,horizon=None,cap=None,block_anchor=None):
    h=np.asarray(h);y=np.asarray(y);base=np.asarray(base)
    if not len(h) or len(h)!=len(y) or len(h)!=len(base) or np.any(np.diff(h)<=0) or initial[0]>=h[0]:raise ValueError('invalid timeline')
    last,delta=initial;pred=[];ages=[];ps=[];attempt=[];success=[];clipped=[];budgets=[]
    anchor=h[0] if block_anchor is None else block_anchor;block=-1;remaining=cap
    for t,yy,b in zip(h,y,base):
        block_now=int((t-anchor)//168);elapsed=int((t-anchor)%168)
        if block_now!=block:remaining=cap;block=block_now
        mu=b+delta;age=t-last;ai,mi=model.indices(mu-threshold,age)
        p=model.probability(mu-threshold,age)
        if policy=='dp':
            hh=horizon if cap is None else min(horizon,168-elapsed)
            buy=bool(table[hh,ai,mi,0 if cap is None else remaining])
        elif policy.startswith('adapt_'):
            _,lo,hi,r=policy.split('_');risk=min(model.ratio*p,1-p)/(model.ratio/(1+model.ratio))
            buy=age>=int(hi) or (age>=int(lo) and risk>=float(r))
        elif policy.startswith('fixed_'):
            cadence=int(policy.split('_')[1]);buy=cadence>0 and (t-anchor)%cadence==0
        else:raise ValueError(policy)
        if cap is not None and remaining<=0:buy=False
        pred.append(mu);ages.append(age);ps.append(p);attempt.append(buy);success.append(buy and np.isfinite(yy));clipped.append(age>model.age or abs(mu-threshold)>model.grid[-1]);budgets.append(-1 if cap is None else remaining)
        if buy:
            if cap is not None:remaining-=1
            if np.isfinite(yy):last=t;delta=yy-b
    return pd.DataFrame(dict(h=h,truth=y,pred=pred,age=ages,p=ps,attempt=attempt,success=success,grid_clip=clipped,budget_before=budgets))

def metrics(trace,threshold,ratio,cost,pcol='p'):
    t=trace[trace.truth.notna()];event=t.truth.to_numpy()<threshold;p=t[pcol].to_numpy();flag=p>=1/(1+ratio);fp=int(np.sum(flag&~event));fn=int(np.sum(~flag&event));n=len(t);attempts=int(trace.attempt.sum());loss=fp+ratio*fn
    return dict(n=n,events=int(event.sum()),attempts=attempts,updates=int(trace.success.sum()),fp=fp,fn=fn,loss=loss,loss_per_hour=loss/n,total_per_hour=(loss+cost*attempts)/n,brier=float(np.mean((p-event)**2)),rmse=float(np.sqrt(np.mean((t.pred-t.truth)**2))),clip_fraction=float(trace.grid_clip.mean()))

def run(a):
    ix=a.index;h=(ix-ix[0]).total_seconds().to_numpy()/3600;y=a.clamp_kn.to_numpy();X=design(a,'lag_two_oil',96)
    tr=ix<pd.Timestamp('2024-04-01');ca=(ix>=pd.Timestamp('2024-04-01'))&(ix<pd.Timestamp('2024-05-01'));te=ix>=pd.Timestamp('2024-05-01');base=X@fit_force(X,y,tr,'lag_two_oil');res=y-base
    qs={lag:lag_q(h,res,tr,lag) for lag in (1,6,24,72,168)};q=qs[24][0];availability=float(np.mean(np.isfinite(y[tr])))
    k=np.flatnonzero(tr&np.isfinite(y))[-1];calinit=(h[k],res[k]);k=np.flatnonzero((tr|ca)&np.isfinite(y))[-1];initial=(h[k],res[k]);anchor=h[te][0]
    errs=[];ages=[];m=BeliefDP(q,availability,5)
    for c in (1,6,24,56,168):
        z=replay(h[ca],y[ca],base[ca],calinit,260,m,f'fixed_{c}');errs.extend(z.truth-z.pred);ages.extend(z.age)
    cdf=ResidualCDF(np.array(errs),np.array(ages));rows=[];monthly=[];traces=[];budgets=[];selections=[]
    def evaluate(model,threshold,ratio,cost,name,policy,table=None,horizon=None,cap=None,case='nominal'):
        t=replay(h[te],y[te],base[te],initial,threshold,model,policy,table,horizon,cap,anchor);t['timestamp']=ix[te];t['p_empirical']=cdf.prob(threshold-t.pred.to_numpy(),t.age.to_numpy())[0];common=dict(threshold=threshold,ratio=ratio,cost=cost,policy=name,budget=cap if cap is not None else -1,case=case)
        for pcol in ('p','p_empirical'):
            rows.append(dict(**common,probability=pcol,**metrics(t,threshold,ratio,cost,pcol)))
            for month,g in t.groupby(t.timestamp.dt.to_period('M')):monthly.append(dict(**common,probability=pcol,month=str(month),**metrics(g,threshold,ratio,cost,pcol)))
        if cap is not None:
            for block,g in t.groupby(((t.h-anchor)//168).astype(int)):
                budgets.append(dict(**common,block=int(block),attempts=int(g.attempt.sum()),success=int(g.success.sum()),opportunities=len(g)))
        if threshold==260 and ratio==5 and cost==.1:traces.append(t.assign(policy=name,case=case,budget=common['budget']))
    fixed=[f'fixed_{c}' for c in (0,1,6,24,56,72,168)]
    adaptive=[f'adapt_{lo}_{hi}_{r:g}' for lo,hi in ((6,72),(6,168),(24,168),(24,336)) for r in (.25,.60,.90)]
    def select(model,threshold,ratio,cost,cap=None):
        # Only April labels used for selection. All candidates share the same initial state.
        for family,candidates in [('fixed',fixed),('adaptive',adaptive)]:
            options=[]
            for pol in candidates:
                z=replay(h[ca],y[ca],base[ca],calinit,threshold,model,pol,cap=cap)
                met=metrics(z,threshold,ratio,cost);options.append((met['total_per_hour'],met['attempts'],pol))
                selections.append(dict(threshold=threshold,ratio=ratio,cost=cost,budget=-1 if cap is None else cap,family=family,policy=pol,cal_total=met['total_per_hour'],cal_attempts=met['attempts']))
            _,_,best=min(options)
            name=f'selected_{family}'+('' if cap is None else f'_week_{cap}')
            evaluate(model,threshold,ratio,cost,name,best,cap=cap)
    for ratio in (1.,5.,20.):
        m=BeliefDP(q,availability,ratio)
        for cost in (.05,.1,.25):
            tab,V=m.solve(72,cost)
            for horizon in (24,72):
                for threshold in (250.,260.,270.):evaluate(m,threshold,ratio,cost,f'dp_{horizon}','dp',tab,horizon)
            for c in (0,1,6,24,56,72,168):
                for threshold in (250.,260.,270.):evaluate(m,threshold,ratio,cost,f'fixed_{c}',f'fixed_{c}')
            for threshold in (250.,260.,270.):select(m,threshold,ratio,cost)
        tab,V=m.solve(168,.1,budget=7)
        for cap,c in [(3,56),(7,24)]:
            for threshold in (250.,260.,270.):
                evaluate(m,threshold,ratio,.1,f'dp_week_{cap}','dp',tab,168,cap)
                evaluate(m,threshold,ratio,.1,f'fixed_week_{cap}',f'fixed_{c}',cap=cap)
                select(m,threshold,ratio,.1,cap)
        print('completed ratio',ratio,flush=True)
    for name,q2,p2 in [('q_half',q/2,availability),('q_double',q*2,availability),('availability_half',q,availability/2),('availability_full',q,1.)]:
        m=BeliefDP(q2,p2,5);tab,V=m.solve(72,.1);evaluate(m,260,5,.1,'dp_72','dp',tab,72,case=name)
    for step in (.5,2.):
        m=BeliefDP(q,availability,5,step=step);tab,V=m.solve(72,.1);evaluate(m,260,5,.1,'dp_72','dp',tab,72,case=f'grid_{step:g}')
    fits=pd.DataFrame([dict(lag_h=l,q_per_h=v,n_pairs=n,selected=l==24,availability=availability) for l,(v,n) in qs.items()]);return pd.DataFrame(rows),pd.DataFrame(monthly),pd.concat(traces,ignore_index=True),pd.DataFrame(budgets),fits,pd.DataFrame(selections)

def main():
    a,_,_=load('data/raw');out=Path('results/v052');out.mkdir(parents=True,exist_ok=True)
    rows,months,traces,budgets,fits,selections=run(a)
    for n,d in [('summary',rows),('monthly',months),('traces',traces),('budget_audit',budgets),('model_fit',fits),('calibration_selection',selections)]:d.to_csv(out/(n+'.csv'),index=False)
    print(fits.to_string(index=False));print(rows.query('threshold==260 and ratio==5 and cost==0.1 and probability=="p"')[['policy','case','attempts','updates','total_per_hour','brier','rmse','clip_fraction']].to_string(index=False))
    plots(rows,months,out)

def plots(rows,months,out):
    import matplotlib.pyplot as plt
    s=rows.query('threshold==260 and ratio==5 and cost==0.1 and probability=="p" and case=="nominal"');fig,ax=plt.subplots(figsize=(8,5))
    labels={'dp_24':('DP 24 h',(-65,-14)), 'dp_72':('DP 72 h',(8,5)), 'fixed_0':('No readings',(5,5)), 'fixed_1':('Hourly',(-40,8)), 'fixed_24':('Daily',(6,5)), 'fixed_56':('3 per week',(6,5)), 'dp_week_3':('DP cap 3',(5,-12)), 'dp_week_7':('DP cap 7',(5,-12)), 'selected_adaptive':('Selected adaptive',(-40,10)), 'selected_fixed':('Selected periodic',(5,5))}
    for r in s.itertuples():
        if r.policy in labels:
            label,offset=labels[r.policy];ax.scatter(r.attempts,r.total_per_hour,marker='D' if r.policy.startswith('dp') else 'o');ax.annotate(label,(r.attempts,r.total_per_hour),xytext=offset,textcoords='offset points',fontsize=8)
    ax.set(xscale='symlog',ylim=(0,.12),xlabel='Attempted readings (May–December)',ylabel='Total hypothetical loss / scored hour',title='Frozen-model sequential monitoring (260 kN, penalty 5×)');fig.tight_layout();fig.savefig(out/'tradeoff.png',dpi=150);plt.close(fig)
    s=months.query('threshold==260 and ratio==5 and cost==0.1 and probability=="p" and case=="nominal" and policy in ["dp_72","fixed_24","dp_week_7","fixed_week_7"]');fig,ax=plt.subplots(figsize=(8,4.5))
    for n,g in s.groupby('policy'):ax.plot(g.month,g.brier,marker='o',label=n)
    ax.set(ylabel='Brier score',title='Monthly probability accuracy (development replay)');ax.legend();fig.autofmt_xdate();fig.tight_layout();fig.savefig(out/'drift.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
