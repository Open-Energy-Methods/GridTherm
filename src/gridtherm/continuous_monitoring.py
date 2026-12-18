"""Continuous policy replay: frozen after April or archive-assisted monthly retraining.
Neither mode inserts unpurchased force observations into the deployment state.
All retrospective targets are for scoring only, except prior labelled archive in rolling mode.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from .adaptive_monitoring import POLICIES, ResidualCDF, train_cdf, replay, score, aggregate
from .data import load
from .reduction import design, fit_force


def run(a, selected):
    ix=a.index;h=(ix-ix[0]).total_seconds().to_numpy()/3600;y=a.clamp_kn.to_numpy();X=design(a,'lag_two_oil',96);months=list(pd.period_range('2024-05','2024-12',freq='M'));policies={p[0]:p for p in POLICIES}
    # Fit a separate model per historical cutoff, and construct candidate-specific calibration CDFs only from earlier labels.
    contexts={};cache={}
    for m in months:
        start=m.start_time;cs=(m-1).start_time;end=(m+1).start_time;tr=ix<cs;ca=(ix>=cs)&(ix<start);te=(ix>=start)&(ix<end)
        base=X@fit_force(X,y,tr,'lag_two_oil');gate=train_cdf(h,y,base,tr);k=np.flatnonzero(tr&np.isfinite(y))[-1]
        contexts[str(m)]=(base,gate,ca,te,(h[k],y[k]-base[k]))
    def get(m,threshold,ratio,name):
        key=(m,threshold,ratio,name)
        if key not in cache:
            base,gate,ca,_,initial=contexts[m];cp,age,_,_,state=replay(h[ca],y[ca],base[ca],policies[name],gate,threshold,ratio,initial)
            cache[key]=ResidualCDF(y[ca]-cp,age),state
        return cache[key]
    # Group duplicate choices across costs and criteria to avoid rerunning identical schedules.
    rows=[];first=str(months[0]);byhour={t:i for i,t in enumerate(h)};unique={}
    for keys,g in selected.groupby(['threshold','ratio','cost','family','criterion']):
        threshold,ratio,cost,family,criterion=keys;g=g.set_index('month');
        for mode in ('frozen','archive_assisted'):
            signature=tuple((first if mode=='frozen' else str(m),g.loc[first if mode=='frozen' else str(m),'policy'],g.loc[first if mode=='frozen' else str(m),'rule']) for m in months)
            key=(threshold,ratio,signature)
            if key not in unique:
                state=None;previous_base=None;out=[]
                for m,(fitmonth,name,rule) in zip(months,signature):
                    base,gate,_,_,_=contexts[fitmonth];test=contexts[str(m)][3];cdf,initial=get(fitmonth,threshold,ratio,name)
                    if state is None:state=initial
                    else:
                        # Re-express the actual last acquired residual in the new baseline, not a new force reading.
                        k=byhour[state[0]];state=(state[0],state[1]+previous_base[k]-base[k])
                    pred,age,attempt,success,state=replay(h[test],y[test],base[test],policies[name],gate,threshold,ratio,state)
                    p,pool=cdf.prob(threshold-pred,age);s=score(y[test],pred,p,pool,attempt,success,threshold,ratio,rule)
                    out.append(dict(month=str(m),policy=name,rule=rule,**s));previous_base=base
                unique[key]=out
            for s in unique[key]:rows.append(dict(threshold=threshold,ratio=ratio,cost=cost,family=family,criterion=criterion,mode=mode,**s,total=s['loss']+cost*s['attempts']))
    return pd.DataFrame(rows)

def main():
    out=Path('results/v051');a,_,_=load('data/raw');sel=pd.read_csv(out/'selected_folds.csv')
    refs=sel[['month','threshold','ratio','cost']].drop_duplicates();refrows=[]
    for cadence in (0,1,24):
        x=refs.copy();x['family']=f'reference_{cadence}';x['criterion']='constant';x['policy']=f'fixed_{cadence}';x['rule']='age';refrows.append(x)
    r=run(a,pd.concat([sel,*refrows],ignore_index=True));s=aggregate(r,['threshold','ratio','cost','family','criterion','mode']);r.to_csv(out/'continuous_folds.csv',index=False);s.to_csv(out/'continuous_summary.csv',index=False)
    print(s.query('threshold==260 and ratio==5 and cost==0.1').to_string(index=False))
if __name__=='__main__':main()
