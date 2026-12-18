"""Research-only conditional force monitoring; thresholds and costs hypothetical."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from scipy.integrate import quad
from scipy.stats import norm
from .data import load
from .reduction import design, fit_force

CADENCES=(0,1,6,24,72,168)
THRESHOLDS=(250.,260.,270.)
RATIOS=(1.,5.,20.)
COSTS=(0.,.01,.05,.1,.25,.5,1.,2.,5.)
PHASES=4

def action(p,ratio):
    if ratio<=0: raise ValueError('positive loss ratio required')
    return np.asarray(p)>=1/(1+ratio)

def schedule(h,cadence,phase):
    if cadence==0:return np.zeros(len(h),bool)
    if cadence<0:raise ValueError('negative cadence')
    return np.mod(h-phase,cadence)==0

def preupdate(h,y,baseline,updates,initial,mode='residual'):
    """Predict before assimilating same-time force. Propagate actual elapsed time."""
    pred=baseline.copy();age=np.full(len(y),np.inf);last=initial
    if last<0 or not np.isfinite(y[last]):raise ValueError('invalid initial observation')
    for i in range(initial+1,len(y)):
        age[i]=h[i]-h[last]
        if mode=='residual':pred[i]=baseline[i]+y[last]-baseline[last]
        elif mode=='raw':pred[i]=y[last]
        if updates[i] and np.isfinite(y[i]):last=i
    return pred,age

def calibrated_prob(pred,age,truth,cal,threshold,shrink=30.):
    """Age-stratified empirical residual CDF; calibration truth only."""
    ok=cal&np.isfinite(truth)&np.isfinite(pred);res=truth[ok]-pred[ok];pooled=np.sort(res)
    if not len(pooled):raise ValueError('empty calibration')
    q=threshold-pred;glob=(np.searchsorted(pooled,q,side='left')+.5)/(len(pooled)+1)
    bins=np.digitize(age,[6,24,72,168,336]);p=glob.copy()
    for b in range(6):
        x=np.sort(res[bins[ok]==b]);m=bins==b
        if len(x):p[m]=(np.searchsorted(x,q[m],side='left')+shrink*glob[m])/(len(x)+shrink)
    return p

def evsi_normal(mu,sd,threshold,corr,ratio):
    """Synthetic joint Gaussian target X and standardised prospective measurement Z.
    Returns target mutual information (nats), prior risk, expected posterior risk, EVSI.
    """
    if sd<=0 or ratio<=0 or not 0<=abs(corr)<1:raise ValueError('invalid distribution')
    rho=abs(corr);z=(threshold-mu)/sd;p=ndtr(z);risk=min(ratio*p,1-p)
    if rho==0:return 0.,risk,risk,0.
    s=np.sqrt(1-rho*rho);cut=np.clip((z-s*ndtri(1/(1+ratio)))/rho,-12,12)
    after=quad(lambda u: norm.pdf(u)*ndtr((rho*u-z)/s),-12,cut,epsabs=1e-10)[0]+quad(lambda u: norm.pdf(u)*ratio*ndtr((z-rho*u)/s),cut,12,epsabs=1e-10)[0]
    return -.5*np.log1p(-rho*rho),risk,after,max(0.,risk-after)

def run_monitoring(a):
    idx=a.index;h=(idx-idx[0]).total_seconds().to_numpy()/3600;y=a.clamp_kn.to_numpy();X=design(a,'lag_two_oil',96);rows=[];preds=[];fits=[]
    for month in pd.period_range('2024-05','2024-12',freq='M'):
        start=month.start_time;cs=(month-1).start_time;end=(month+1).start_time
        train=idx<cs;cal=(idx>=cs)&(idx<start);test=(idx>=start)&(idx<end);score=test&np.isfinite(y);initial=np.flatnonzero(train&np.isfinite(y))[-1]
        coef=fit_force(X,y,train,'lag_two_oil');base=X@coef
        fits.append(dict(month=str(month),n_train=int((train&np.isfinite(y)).sum()),n_cal=int((cal&np.isfinite(y)).sum()),n_test=int(score.sum()),initial=str(idx[initial]),offset=coef[0],winding=coef[1],structure=coef[2]))
        for phase in range(PHASES):
            for method,cadence in [('fixed',0)]+[(m,c) for m in ['residual','raw'] for c in CADENCES]:
                shift=cadence*phase//PHASES;updates=schedule(h,cadence,shift)&(cal|test)
                pred,age=preupdate(h,y,base,updates,initial,method)
                if method=='fixed':age=np.full(len(y),np.inf)
                n=int(score.sum());attempts=int((test&updates).sum());success=int((score&updates).sum())
                for threshold in THRESHOLDS:
                    p=calibrated_prob(pred,age,y,cal,threshold);event=y[score]<threshold;pp=p[score];err=pred[score]-y[score]
                    for ratio in RATIOS:
                        act=action(pp,ratio);fn=int((~act&event).sum());fp=int((act&~event).sum())
                        rows.append(dict(month=str(month),phase=phase,method=method,cadence=cadence,threshold=threshold,miss_ratio=ratio,n=n,attempts=attempts,updates=success,events=int(event.sum()),fp=fp,fn=fn,loss=fp+ratio*fn,brier_sum=float(np.sum((pp-event)**2)),sse=float(err@err),alerts=int(act.sum())))
                    if threshold==260 and phase==0:
                        preds.append(pd.DataFrame(dict(month=str(month),timestamp=idx[score],method=method,cadence=cadence,truth=y[score],prediction=pred[score],prob=pp,age_h=age[score],scheduled=updates[score])))
    return pd.DataFrame(rows),pd.concat(preds,ignore_index=True),pd.DataFrame(fits)

def summarise(rows):
    keys=['method','cadence','threshold','miss_ratio'];s=rows.groupby(keys,as_index=False)[['n','attempts','updates','events','fp','fn','loss','brier_sum','sse','alerts']].sum()
    s['loss_per_hour']=s.loss/s.n;s['attempts_per_hour']=s.attempts/s.n;s['brier']=s.brier_sum/s.n;s['rmse']=np.sqrt(s.sse/s.n);s['event_rate']=s.events/s.n;s['alert_rate']=s.alerts/s.n
    fixed=s[s.method=='fixed'][['threshold','miss_ratio','loss_per_hour']].rename(columns={'loss_per_hour':'fixed_loss'})
    s=s.merge(fixed,on=['threshold','miss_ratio']);s['gross_value_per_hour']=s.fixed_loss-s.loss_per_hour;s['break_even_vs_fixed']=np.divide(s.gross_value_per_hour,s.attempts_per_hour,out=np.full(len(s),np.nan),where=s.attempts_per_hour>0)
    costs=[]
    for c in COSTS:
        x=s.copy();x['cost_per_attempt']=c;x['total_loss_per_hour']=x.loss_per_hour+c*x.attempts_per_hour
        for (t,r),g in x.groupby(['threshold','miss_ratio']):
            best=g.sort_values(['total_loss_per_hour','attempts_per_hour','method','cadence']).iloc[0]
            costs.append(best[['threshold','miss_ratio','cost_per_attempt','method','cadence','total_loss_per_hour','loss_per_hour','attempts_per_hour']].to_dict())
    return s,pd.DataFrame(costs)

def main():
    out=Path('results/v050');out.mkdir(parents=True,exist_ok=True);a,_,_=load('data/raw');rows,pred,fit=run_monitoring(a);s,cost=summarise(rows)
    rows.to_csv(out/'monitoring_folds.csv',index=False);pred.to_csv(out/'monitoring_predictions.csv',index=False);fit.to_csv(out/'rolling_fit.csv',index=False);s.to_csv(out/'monitoring_summary.csv',index=False);cost.to_csv(out/'cost_policy.csv',index=False)
    rr=[]
    for mu in [245,250,255,260,265,270,275]:
        for rho in [0.,.2,.5,.8,.95]:
            for r in RATIOS:
                eig,prior,post,v=evsi_normal(mu,5,260,rho,r);rr.append(dict(mean_kn=mu,sd_kn=5,threshold_kn=260,correlation=rho,miss_ratio=r,eig_nats=eig,prior_risk=prior,posterior_risk=post,evsi=v))
    e=pd.DataFrame(rr);e.to_csv(out/'gaussian_evsi.csv',index=False)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.5));g=s[(s.threshold==260)&(s.miss_ratio==5)]
    for method,group in g.groupby('method'):
        ax.scatter(group.attempts_per_hour,group.loss_per_hour,label=method)
        for v in group.itertuples():
            if method=='residual':ax.annotate(str(v.cadence),(v.attempts_per_hour,v.loss_per_hour),xytext=(3,3),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Attempted readings per scored hour',ylabel='Decision loss per scored hour',title='Monitoring trade-offs (development data, hypothetical costs)');ax.legend();fig.tight_layout();fig.savefig(out/'monitoring_tradeoff.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5));g=e[e.miss_ratio==5]
    for rho,group in g.groupby('correlation'):ax.plot(group.mean_kn,group.evsi,marker='o',label=f'correlation {rho:g}')
    ax.set(xlabel='Prior mean force [kN]',ylabel='EVSI [normalised loss units]',title='Gaussian decision benchmark (hypothetical threshold 260 kN)');ax.legend();fig.tight_layout();fig.savefig(out/'gaussian_evsi.png',dpi=150);plt.close(fig)
    print(s.query('threshold==260 and miss_ratio==5')[['method','cadence','rmse','brier','loss_per_hour','attempts_per_hour','break_even_vs_fixed']].to_string(index=False));print(cost.query('threshold==260 and miss_ratio==5').to_string(index=False));print(fit.to_string(index=False))
if __name__=='__main__':main()
