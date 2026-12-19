"""Summarize frozen v0.6.6 studies and render reproducible figures."""
from pathlib import Path
import json,platform,sys
import numpy as np
import pandas as pd
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    out=Path('results/v066');a=pd.read_csv(out/'static_ablation.csv');h=pd.read_csv(out/'hourly.csv');p=pd.read_csv(out/'paired.csv');s=pd.read_csv(out/'summary.csv');c=pd.read_csv(out/'centered_audit.csv');n=h[h.policy=='nonlinear'];base=float(s.loc[s.policy=='fixed_v065','mean_ens_mwh'].iloc[0]);gain=(a.nlp_best-a.fixed).sum()
    meta=dict(static_cases=len(a),static_nlp_runs=len(a)*3,static_nlp_success=int(a.nlp_successes.sum()),mean_static_mw={k:float(a[k].mean()) for k in ['fixed','radius_only','centered','nlp_best']},centered_recovered_fraction=float((a.centered-a.fixed).sum()/gain),radius_only_recovered_fraction=float((a.radius_only-a.fixed).sum()/gain),max_local_reference_gap_mw=float((a.nlp_best-a.centered).max()),certificate_points=int(c.accepted.sum()),certificate_failed=int(c.failed.sum()),hourly_cases=len(h),electrical_violations=int(h.electrical_violation.sum()),thermal_violations=int(h.thermal_violation.sum()),hourly_nlp_success=int(n.nlp_success.sum()),hourly_nlp_feasible_accepted=int(n.nlp_accepted.sum()),block6_count=int(h.seed_served.notna().sum()),block6_refinements=int(h[h.policy=='block6'].steps.sum()),block6_wins=int((p.block6<p.adaptive-1e-6).sum()),block6_losses=int((p.block6>p.adaptive+1e-6).sum()),ens_reduction_pct={r.policy:100*(base-r.mean_ens_mwh)/base for r in s.itertuples()},external_pandapower_v066_executed=False,python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__)
    (out/'audit.json').write_text(json.dumps(meta,indent=2)+'\n')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
    f,ax=plt.subplots(figsize=(8,4.2));z=a[a.case==2];x=np.arange(len(z));w=.23
    for i,(k,l) in enumerate([('fixed','Fixed restriction'),('centered','Adaptive'),('nlp_best','Local nonlinear')]):ax.bar(x+(i-1)*w,z[k],w,label=l)
    ax.set_xticks(x,z.topology,rotation=35,ha='right');ax.set_ylabel('Served demand (MW)');ax.legend(frameon=False,ncol=3,loc='upper center');ax.set_title('Original CIGRE demand: static operating configurations');f.tight_layout();f.savefig(out/'static_comparison.png');plt.close(f)
    f,ax=plt.subplots(figsize=(8,4.3));order=['fixed_v065','adaptive','nonlinear','block6'];labels=['Fixed v0.6.5','Adaptive','Local nonlinear','6-h block'];val=s.set_index('policy').loc[order,'mean_ens_mwh'];bars=ax.bar(labels,val);ax.bar_label(bars,fmt='%.2f',padding=3);ax.set_ylim(0,base*1.17);ax.set_ylabel('Mean 48-h ENS (MWh)');ax.set_title('Twelve deterministic weather–contingency cases');f.tight_layout();f.savefig(out/'ens_comparison.png');plt.close(f)
    f,ax=plt.subplots(figsize=(9,4.6));z=h[(h.weather=='hot')&(h.event=='T1')];
    for key,label in [('adaptive','Adaptive'),('block6','Six-hour block'),('nonlinear','Local nonlinear')]:
        r=z[z.policy==key];ax.plot(r.hour,r.peak_hot,label=label)
    ax.axhline(110,ls='--',label='Illustrative limit');ax.axvspan(28,36,alpha=.12,label='Outage');ax.set(xlabel='Hour',ylabel='Upper hotspot enclosure (°C)',title='Hot weather, T1 contingency');ax.legend(frameon=False,ncol=2);f.tight_layout();f.savefig(out/'hot_thermal_replay.png');plt.close(f)
if __name__=='__main__':main()
