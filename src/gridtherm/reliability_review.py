"""Post-process the annual paired ensemble without treating hours as independent samples."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .reliability import ci,MODES,POLICIES

def main():
    out=Path('results/v063');a=pd.read_csv(out/'annual.csv');ev=pd.read_csv(out/'events.csv');s=pd.read_csv(out/'summary.csv');v=pd.read_csv(out/'availability.csv');c=pd.read_csv(out/'convergence.csv');rows=[]
    for pol,g in a.groupby('policy'):
        z=g.pivot(index='year',columns='mode',values='eens')
        for ref in ('matched_constant','independent_weather'):
            m,l,u,_=ci(z.shared_weather-z[ref]);rows.append(dict(policy=pol,reference=ref,shared_minus_reference=m,lo=l,hi=u,reference_mean=z[ref].mean(),relative_change=m/z[ref].mean()))
    pd.DataFrame(rows).to_csv(out/'weather_paired.csv',index=False,float_format='%.10g')
    rows=[]
    for mode,g in a.groupby('mode'):
        z=g.pivot(index='year',columns='policy',values='eens')
        for ref,pol in [('static','thermal'),('static_storage','thermal_storage'),('thermal','thermal_storage'),('thermal_storage','thermal_storage_shift'),('static','thermal_storage_shift')]:
            m,l,u,_=ci(z[ref]-z[pol]);rows.append(dict(mode=mode,reference=ref,policy=pol,mean_reduction=m,lo=l,hi=u,relative_reduction=m/z[ref].mean()))
    pd.DataFrame(rows).to_csv(out/'resource_paired.csv',index=False,float_format='%.10g')
    es=ev.groupby(['mode','policy']).agg(events=('duration_h','size'),mean_duration=('duration_h','mean'),p95_duration=('duration_h',lambda x:x.quantile(.95)),p99_duration=('duration_h',lambda x:x.quantile(.99)),max_duration=('duration_h','max'),mean_severity=('severity_mwh','mean'),p95_severity=('severity_mwh',lambda x:x.quantile(.95)),p99_severity=('severity_mwh',lambda x:x.quantile(.99)),max_severity=('severity_mwh','max')).reset_index();es.to_csv(out/'event_summary.csv',index=False,float_format='%.10g')
    labels=['Static','Thermal','Static + storage','Thermal + storage','Thermal + storage + shift'];modes=['Matched constant','Independent weather','Shared weather']
    fig,ax=plt.subplots(figsize=(11,5.8));x=np.arange(5);width=.25
    for i,mode in enumerate(MODES):
        q=s.set_index(['mode','policy']).loc[mode].loc[list(POLICIES)];ax.bar(x+(i-1)*width,q.eens,width,label=modes[i],yerr=[q.eens-q.eens_lo,q.eens_hi-q.eens],capsize=2)
    ax.set_xticks(x,labels,rotation=17,ha='right');ax.set_ylabel('Expected unserved energy (MWh/year)');ax.set_title('Chronological reliability: policy and outage-dependence effects');ax.legend();ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(out/'reliability_comparison.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.4,4.8))
    for mode,label in zip(MODES,modes):
        q=c[(c['mode']==mode)&(c.policy==POLICIES[-1])];ax.plot(q.years,q['mean'],marker='o',label=label);ax.fill_between(q.years,q.lo,q.hi,alpha=.13)
    ax.set_xlabel('Independent synthetic years per outage model');ax.set_ylabel('EENS (MWh/year)');ax.set_title('Monte Carlo convergence: thermal + storage + shift');ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(out/'convergence.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.4,4.8))
    for mode,label in zip(MODES,modes):
        q=np.sort(ev[(ev['mode']==mode)&(ev.policy==POLICIES[-1])].severity_mwh.to_numpy());ax.step(q,1-np.arange(len(q))/len(q),where='post',label=label)
    ax.set_yscale('log');ax.set_xlabel('Base-load shortfall event energy (MWh)');ax.set_ylabel('Empirical exceedance fraction');ax.set_title('Shortfall severity distribution (events within scored years)');ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(out/'event_severity.png',dpi=150);plt.close(fig)
    print(pd.DataFrame(rows).to_string(index=False));print(es[es.policy==POLICIES[-1]].to_string(index=False))
if __name__=='__main__':main()
