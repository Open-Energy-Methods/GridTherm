"""Independent forward dynamic programming and statistical diagnostics for v0.7.0-B."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from .cigre_chronological_is import path_model,backward,stratified,HOURS,WARM

def forward_exact(P,event,pi,hours,warm,threshold):
    # Keep capped count distribution AND uncapped first/second moments in each bin.
    # This is independent of the backward conditional path sampler.
    mass=np.zeros((threshold+1,len(pi)));mass[0]=pi;first=np.zeros_like(mass);second=np.zeros_like(mass)
    for i in range(hours+warm):
        if i:
            mass=mass@P;first=first@P;second=second@P
        if i>=warm:
            for j in np.flatnonzero(event):
                for k in range(threshold,-1,-1):
                    m,f,s=mass[k,j],first[k,j],second[k,j];z=min(k+1,threshold)
                    mass[k,j]=first[k,j]=second[k,j]=0.
                    mass[z,j]+=m;first[z,j]+=f+m;second[z,j]+=s+2*f+m
    p=mass[-1].sum();mean=first.sum();var=second.sum()-mean**2
    return dict(p=p,count_mean=mean,count_var=var,tail_count_mean=first[-1].sum(),mass=mass.sum(),conditional_mean=first[-1].sum()/p if p else np.nan)

def ordinary(x):
    x=np.asarray(x);m=x.mean();se=x.std(ddof=1)/np.sqrt(len(x));h=t.ppf(.975,len(x)-1)*se;return m,se,m-h,m+h

def main():
    dest=Path('results/v070b');P,event,pi=path_model();ex=forward_exact(P,event,pi,HOURS,WARM,24);p=ex['p'];H=backward(P,event,HOURS,WARM,24);assert abs(p-pi@H[0,24])<1e-10;assert abs(ex['mass']-1)<1e-10
    x=pd.read_csv(dest/'count_paths.csv');x['tail_count']=x.both_down*(x.both_down>=24);x['p']=p;rows=[]
    assert np.max(abs(x.loc[x.stratum==0,'log_lr']-np.log(1-p)))<1e-8
    assert np.max(abs(x.loc[x.stratum==1,'log_lr']-np.log(p)))<1e-8
    assert np.max(abs(x.loc[x.stratum==-1,'log_lr']))<1e-8
    for metric,exact in [('both_down',ex['count_mean']),('tail_count',ex['tail_count_mean'])]:
        m,se,l,h=ordinary(x[x.stratum==-1][metric]);rows.append(dict(metric=metric,method='ordinary',n=2000,exact=exact,estimate=m,se=se,low=l,high=h))
        s=stratified(x[x.stratum>=0],(metric,)).iloc[0];rows.append(dict(metric=metric,method='balanced_strata',n=2000,exact=exact,estimate=s.estimate,se=s.se,low=s.low,high=s.high))
    pd.DataFrame(rows).to_csv(dest/'count_estimates.csv',index=False)
    # The event probability is known from DP, not estimated by the conditional sample.
    pd.DataFrame([ex|dict(backward_p=float(pi@H[0,24]),ordinary_event_frequency=(x[x.stratum==-1].both_down>=24).mean(),balanced_mixture_ess=2000/(2*((1-p)**2+p**2)),max_abs_log_lr_error=float(max(np.max(abs(x.loc[x.stratum==0,'log_lr']-np.log(1-p))),np.max(abs(x.loc[x.stratum==1,'log_lr']-np.log(p))))))]).to_csv(dest/'exact_path.csv',index=False)
    if (dest/'conditional_annual.csv').exists():
        y=pd.read_csv(dest/'conditional_annual.csv');a=pd.read_csv(dest/'ordinary_annual.csv');a=a[a['mode']=='shared_weather'];rows=[]
        n=len(y);a=a.sort_values('rep').iloc[:n];assert len(a)==n
        for metric in ('eens','lole','both_down'):
            m,se,l,h=ordinary(a[metric]);rows.append(dict(metric=metric,method='ordinary',n=n,estimate=m,se=se,low=l,high=h))
            s=stratified(y,(metric,)).iloc[0];rows.append(dict(metric=metric,method='balanced_strata',n=n,estimate=s.estimate,se=s.se,low=s.low,high=s.high))
        pd.DataFrame(rows).to_csv(dest/'annual_comparison.csv',index=False)
        # Severe-year EENS contribution, not EENS during the outage hours only.
        z=y.loc[y.stratum==1,'eens'].to_numpy();m,se,l,h=ordinary(p*z)
        pilot=y.groupby('stratum').eens.std();fraction=p*pilot[1]/((1-p)*pilot[0]+p*pilot[1])
        all_a=pd.read_csv(dest/'ordinary_annual.csv');all_a=all_a[all_a['mode']=='shared_weather'].sort_values('rep')
        tail=[dict(method='conditional',n=len(z),event_years=len(z),estimate=m,se=se,low=l,high=h)]
        for n in (16,32):
            b=all_a.iloc[:n];hit=b.both_down>=24
            if len(b)!=n:continue
            v=b.eens*hit
            # With zero observed rare events the plug-in variance is zero; do not report a misleading interval.
            m,se,l,h=ordinary(v) if hit.sum()>=2 else (v.mean(),np.nan,np.nan,np.nan)
            tail.append(dict(method='ordinary',n=n,event_years=int(hit.sum()),estimate=m,se=se,low=l,high=h))
        pd.DataFrame(tail).to_csv(dest/'severe_year_eens.csv',index=False)
        pd.DataFrame([dict(p=p,pilot_sd_nonsevere=pilot[0],pilot_sd_severe=pilot[1],neyman_severe_fraction=fraction)]).to_csv(dest/'allocation_diagnostic.csv',index=False)
if __name__=='__main__':main()
