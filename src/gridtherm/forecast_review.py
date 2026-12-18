"""Paired scenario analysis and conditional service-continuity summaries (not probability-weighted)."""
from pathlib import Path
import numpy as np
import pandas as pd
from .network_dispatch import scenarios

def main():
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path('results/v062');a=pd.read_csv(out/'scenario_metrics.csv');h=pd.read_csv(out/'hourly.csv');s=pd.read_csv(out/'summary.csv');w=a.pivot(index=['scenario','weather','event'],columns='policy',values='ens_mwh').reset_index()
    comparisons=[('forecast_penalty','rolling_tight_PQ','perfect_tight_PQ'),('reactive_benefit','rolling_tight_P_only','rolling_tight_PQ'),('thermal_benefit','rolling_tight_static_PQ','rolling_tight_PQ'),('tight_bound_benefit_no_Q','rolling_P_only','rolling_tight_P_only'),('tight_bound_benefit_Q','rolling_PQ','rolling_tight_PQ'),('forecast_reserve_benefit','rolling_PQ','rolling_reserve_PQ')]
    rows=[]
    for name,base,other in comparisons:
        for _,r in w.iterrows():rows.append(dict(comparison=name,scenario=r.scenario,weather=r.weather,event=r.event,first=base,second=other,first_ens=r[base],second_ens=r[other],difference_mwh=r[base]-r[other]))
    paired=pd.DataFrame(rows);paired.to_csv(out/'paired_results.csv',index=False,float_format='%.10g');agg=paired.groupby('comparison').difference_mwh.agg(['mean','median','min','max','count']).reset_index();agg['positive_cases']=paired.groupby('comparison').difference_mwh.apply(lambda x:(x>1e-6).sum()).values;agg['negative_cases']=paired.groupby('comparison').difference_mwh.apply(lambda x:(x< -1e-6).sum()).values;agg.to_csv(out/'paired_summary.csv',index=False,float_format='%.10g')
    meta=[]
    for x in scenarios(len(w)):
        bad=~x.available.all(axis=1)|~x.tie;first=np.flatnonzero(bad);phase=np.full(72,'normal',object)
        if len(first):phase[:first[0]]='before';phase[first[0]:first[-1]+1]='contingency';phase[first[-1]+1:]='after'
        for t in range(72):meta.append(dict(scenario=x.id,hour=t,phase=phase[t],demand_mw=x.demand[t].sum()))
    h=h.merge(pd.DataFrame(meta),on=['scenario','hour'],validate='many_to_one');h['base_shortage_hour']=h.ens_mwh>1e-6
    phase=h.groupby(['policy','phase']).agg(hours=('hour','size'),base_ens_mwh=('ens_mwh','sum'),demand_mwh=('demand_mw','sum'),shortage_hours=('base_shortage_hour','sum')).reset_index();phase['base_unserved_fraction']=phase.base_ens_mwh/phase.demand_mwh;phase.to_csv(out/'service_by_phase.csv',index=False,float_format='%.10g')
    g=a.groupby(['weather','event','policy']).ens_mwh.agg(['mean','min','max','count']).reset_index();g.to_csv(out/'weather_event_summary.csv',index=False,float_format='%.10g')
    names={'perfect_tight_PQ':'Perfect information, tight P–Q','rolling_tight_PQ':'Rolling, tight P–Q','rolling_tight_static_PQ':'Rolling, static limit','rolling_tight_P_only':'Rolling, no Q support','rolling_P_only':'Rolling, original no Q support','rolling_PQ':'Rolling, original P–Q'}
    d=s[s.policy.isin(names)].sort_values('mean_ens');fig,ax=plt.subplots(figsize=(10,5));bars=ax.barh(d.policy.map(names),d.mean_ens);ax.bar_label(bars,fmt='%.2f',padding=3);ax.set(xlabel='Mean unserved energy per 72 h (MWh)',title='Forecast and electrical restriction trade-offs (36 synthetic cases)');ax.set_xlim(0,d.mean_ens.max()*1.12);fig.tight_layout();fig.savefig(out/'dispatch_comparison.png',dpi=160);plt.close(fig)
    pol=['perfect_tight_PQ','rolling_tight_PQ','rolling_tight_static_PQ','rolling_tight_P_only'];z=a[a.policy.isin(pol)].groupby(['event','policy']).ens_mwh.mean().unstack();ax=z[pol].plot.bar(figsize=(10,5),rot=0);ax.set(xlabel='Synthetic contingency',ylabel='Mean unserved energy (MWh)',title='Conditional service continuity by contingency');ax.legend([names[k] for k in pol],fontsize=8);ax.figure.tight_layout();ax.figure.savefig(out/'contingency_comparison.png',dpi=160);plt.close(ax.figure)
    print(agg.to_string(index=False));print(phase[phase.policy.isin(pol)].to_string(index=False))
if __name__=='__main__':main()
