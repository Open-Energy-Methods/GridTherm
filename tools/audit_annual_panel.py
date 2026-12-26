"""Audit archived aggregate GT-231J evidence; does not execute the solver."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def audit(root=ROOT):
    p=Path(root)/'research/qualification_v090'
    s=pd.read_csv(p/'annual_seed_comparison.csv')
    c=pd.read_csv(p/'annual_controller_comparison.csv').set_index('mode')
    l=pd.read_csv(p/'annual_energy_ledger.csv')
    seeds=set(range(45900,45904)); modes={'ranked','refined','adaptive'}
    keys={(seed,mode) for seed in seeds for mode in modes}
    assert set(zip(s.seed,s['mode']))==keys and len(s)==12 and s.hours.eq(8760).all()
    assert set(c.index)==modes and len(c)==3
    assert len(l)==36 and set(zip(l.seed,l['mode'],l.period))=={(seed,mode,period) for seed,mode in keys for period in ('warmup','scored','whole')}
    def close(a,b):
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-7)
    for seed,mode in sorted(keys):
        x=s[(s.seed==seed)&(s['mode']==mode)].iloc[0]
        q=pd.read_csv(p/str(seed)/'summary.csv').set_index('mode').loc[mode]
        assert q.complete_year and q.hours==8760 and q.matched_hours==9480 and q.over==q.over_margin==0
        for k in ('ens','lole','hot','oil','discharge','ens_boundary_credit_sensitivity'):
            close(x[k],q[k])
        a=l[(l.seed==seed)&(l['mode']==mode)].set_index('period')
        assert a.loc['warmup','hours']==720 and a.loc['scored','hours']==8760 and a.loc['whole','hours']==9480
        assert np.isfinite(a.select_dtypes('number')).all().all()
        close(a.loc['warmup','end_SOC_MWh'],a.loc['scored','start_SOC_MWh'])
        close(a.loc['scored','ENS_MWh'],x.ens)
        close(a.loc['scored','discharge_MWh'],x.discharge)
        close(a.loc['scored','ENS_net_SOC_credit_sensitivity_MWh'],x.ens_boundary_credit_sensitivity)
        close(a.charge_MWh-a.discharge_MWh-(a.end_SOC_MWh-a.start_SOC_MWh),a.conversion_loss_MWh)
        for k in ('ENS_MWh','charge_MWh','discharge_MWh','conversion_loss_MWh'):
            close(a.loc['warmup',k]+a.loc['scored',k],a.loc['whole',k])
        close(a.SOC_balance_residual_MWh,0)
        ref=s[(s.seed==seed)&(s['mode']=='ranked')].iloc[0]
        close(x.ENS_reduction_pct,100*(ref.ens-x.ens)/ref.ens)
        if mode!='ranked': assert x.ens<ref.ens and x.lole>ref.lole
    for mode,g in s.groupby('mode'):
        q=c.loc[mode]
        assert q.scored_scenario_hours==35040
        for k,v in {'ENS_MWh':g.ens.sum(),'shortage_hours':g.lole.sum(),'peak_hot_C':g.hot.max(),'peak_oil_C':g.oil.max(),'battery_discharge_MWh':g.discharge.sum(),'min_seed_ENS_reduction_pct':g.ENS_reduction_pct.min(),'max_seed_ENS_reduction_pct':g.ENS_reduction_pct.max(),'boundary_credit_sensitivity_MWh':g.ens_boundary_credit_sensitivity.sum()}.items(): close(q[k],v)
        close(q.ENS_reduction_vs_ranked_pct,100*(c.loc['ranked','ENS_MWh']-q.ENS_MWh)/c.loc['ranked','ENS_MWh'])
    h=pd.read_csv(p/'historical_comparison.csv')
    assert len(h)==75 and not h.duplicated(['seed','archive_stage','mode']).any() and h.max_hourly_ENS_difference.eq(0).all()
    r=pd.concat([pd.read_csv(p/str(seed)/'resume_validation.csv') for seed in seeds])
    assert len(r)==8 and set(zip(r.seed,r['mode']))=={(seed,m) for seed in seeds for m in ('refined','adaptive')} and r.compared_hours.eq(12).all() and r.max_numeric_difference.eq(0).all()
    q=json.loads((p/'qualification.json').read_text())
    assert q['completed_years']==4 and q['scored_scenario_hours']==35040 and q['panel_coverage']==1 and q['thermal_violations']==q['margin_violations']==0
    assert q['historical_ENS_comparison_groups']==len(h) and q['restart_trajectories']==len(r)
    return dict(seed_policy_paths=len(s),scored_scenario_hours=35040,historical_groups=len(h),restart_trajectories=len(r),max_SOC_residual_MWh=float(l.SOC_balance_residual_MWh.abs().max()),scope='archived aggregates, not solver replay')
if __name__=='__main__': print(json.dumps(audit(),indent=2))
