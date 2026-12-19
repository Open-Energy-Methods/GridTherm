"""Paired year-level summaries, pilot convergence diagnostics and figures."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

def interval(x):
    x=np.asarray(x);m=x.mean();h=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return m,m-h,m+h

def main():
    p=Path('results/v068');a=pd.read_csv(p/'annual.csv');b=pd.read_csv(p/'capacity_annual.csv');base=b[(b.extra==0)&(b.firm==0)];x=a[a.policy=='storage_original'].pivot(index='rep',columns='mode',values='eens');rows=[]
    for first,second in [('matched_constant','independent_weather'),('independent_weather','shared_weather'),('matched_constant','shared_weather')]:
        mean,low,high=interval(x[second]-x[first]);rows.append(dict(reference=first,comparison=second,mean=mean,low=low,high=high))
    pd.DataFrame(rows).to_csv(p/'weather_paired.csv',index=False)
    a[a.policy=='static'].groupby('mode')[['transformer_down','line_down','both_down','stress']].mean().to_csv(p/'availability.csv')
    rows=[]
    for n in (2,4,8):
        for mode,g in a[(a.rep<n)&(a.policy=='storage_original')].groupby('mode'):
            mean,low,high=interval(g.eens);rows.append(dict(years=n,mode=mode,eens=mean,low=low,high=high))
    pd.DataFrame(rows).to_csv(p/'convergence.csv',index=False)
    c=a[(a.rep<4)&(a['mode']=='shared_weather')].groupby('policy')[['eens','lole']].mean();d=base.groupby('policy')[['eens','lole']].mean();z=c.join(d,lsuffix='_proportional',rsuffix='_head_priority');z.to_csv(p/'dispatch_sensitivity.csv')
    # all intervals are conditional on this toy generator and paired years, not physical uncertainty.
    bx=base.pivot(index='rep',columns='policy',values='eens');rows=[]
    for name in ('storage_original','storage_heads','storage_second'):
        m,l,h=interval(bx.thermal_der-bx[name]);rows.append(dict(policy=name,mean=m,low=l,high=h))
    pd.DataFrame(rows).to_csv(p/'refined_placement_paired.csv',index=False)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.6));z[['eens_proportional','eens_head_priority']].plot.bar(ax=ax);ax.set_ylabel('Mean annual ENS (MWh)');ax.set_title('Shared-weather dispatch priority sensitivity (4 matched years)');ax.legend(['Proportional','Head priority']);ax.tick_params(axis='x',rotation=25);fig.tight_layout();fig.savefig(p/'dispatch_sensitivity.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.6));v=pd.read_csv(p/'capacity_curves.csv');v=v[v.kind=='ELCC'];
    for bus,g in v.groupby('bus'):ax.plot(g.mw,g.eens,marker='o',label=f'Bus {bus}')
    ax.axhline(v.target.iloc[0],ls='--',label='No-storage reference EENS');ax.set_xlabel('Additional constant load (MW)');ax.set_ylabel('Mean annual ENS (MWh)');ax.legend();ax.set_title('Locational load-equivalent capacity pilot');fig.tight_layout();fig.savefig(p/'locational_elcc.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
