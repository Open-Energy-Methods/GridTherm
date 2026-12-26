"""Audit archived aggregate GT-231J evidence; does not execute the solver."""
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit_shortage_thresholds import audit as audit_thresholds
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def require(condition, label):
    if not condition:
        raise ValueError(f"Annual evidence mismatch: {label}")


def audit(root=ROOT):
    p=Path(root)/'research/qualification_v090'
    s=pd.read_csv(p/'annual_seed_comparison.csv')
    c=pd.read_csv(p/'annual_controller_comparison.csv').set_index('mode')
    l=pd.read_csv(p/'annual_energy_ledger.csv')
    seeds=set(range(45900,45904)); modes={'ranked','refined','adaptive'}
    keys={(seed,mode) for seed in seeds for mode in modes}
    require(set(zip(s.seed,s['mode']))==keys and len(s)==12 and s.hours.eq(8760).all(), "seed and policy coverage")
    require(set(c.index)==modes and len(c)==3, "controller coverage")
    require(len(l)==36 and set(zip(l.seed,l['mode'],l.period))=={(seed,mode,period) for seed,mode in keys for period in ('warmup','scored','whole')}, "ledger coverage")
    def close(a,b):
        require(np.isfinite(a).all() and np.isfinite(b).all(), "non-finite comparison")
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-7,equal_nan=False)
    for seed,mode in sorted(keys):
        x=s[(s.seed==seed)&(s['mode']==mode)].iloc[0]
        q=pd.read_csv(p/str(seed)/'summary.csv').set_index('mode').loc[mode]
        require(q.complete_year and q.hours==8760 and q.matched_hours==9480 and q.over==q.over_margin==0, "annual completeness or thermal limits")
        for k in ('ens','lole','hot','oil','discharge','ens_boundary_credit_sensitivity'):
            close(x[k],q[k])
        a=l[(l.seed==seed)&(l['mode']==mode)].set_index('period')
        require(a.loc['warmup','hours']==720 and a.loc['scored','hours']==8760 and a.loc['whole','hours']==9480, "period hours")
        require(np.isfinite(a.select_dtypes('number')).all().all(), "finite ledger values")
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
        # Outcome direction belongs to the frozen regression test, not data validation.
    for mode,g in s.groupby('mode'):
        q=c.loc[mode]
        require(q.scored_scenario_hours==35040, "scenario hours")
        for k,v in {'ENS_MWh':g.ens.sum(),'shortage_hours':g.lole.sum(),'peak_hot_C':g.hot.max(),'peak_oil_C':g.oil.max(),'battery_discharge_MWh':g.discharge.sum(),'min_seed_ENS_reduction_pct':g.ENS_reduction_pct.min(),'max_seed_ENS_reduction_pct':g.ENS_reduction_pct.max(),'boundary_credit_sensitivity_MWh':g.ens_boundary_credit_sensitivity.sum()}.items(): close(q[k],v)
        close(q.ENS_reduction_vs_ranked_pct,100*(c.loc['ranked','ENS_MWh']-q.ENS_MWh)/c.loc['ranked','ENS_MWh'])
    h=pd.read_csv(p/'historical_comparison.csv')
    require(len(h)==75 and not h.duplicated(['seed','archive_stage','mode']).any() and h.max_hourly_ENS_difference.eq(0).all(), "historical comparison")
    r=pd.concat([pd.read_csv(p/str(seed)/'resume_validation.csv') for seed in seeds])
    require(len(r)==8 and set(zip(r.seed,r['mode']))=={(seed,m) for seed in seeds for m in ('refined','adaptive')} and r.compared_hours.eq(12).all() and r.max_numeric_difference.eq(0).all(), "restart evidence")
    q=json.loads((p/'qualification.json').read_text())
    require(q['completed_years']==4 and q['scored_scenario_hours']==35040 and q['panel_coverage']==1 and q['thermal_violations']==q['margin_violations']==0, "qualification bounds")
    require(q['historical_ENS_comparison_groups']==len(h) and q['restart_trajectories']==len(r), "qualification counts")
    require(q["restart_max_numeric_difference"] == q["historical_max_hourly_ENS_difference_MWh"] == 0,
            "reported differences")
    require(q["partial_years"] == 0 and q["matched_policy_seed_rows"] == 12
            and q["restart_hours_per_trajectory"] == 12 and r.checkpoint_length.eq(9480).all(),
            "run boundaries")
    audit_thresholds(p)
    return dict(seed_policy_paths=len(s),scored_scenario_hours=35040,historical_groups=len(h),restart_trajectories=len(r),max_SOC_residual_MWh=float(l.SOC_balance_residual_MWh.abs().max()),scope='archived aggregates, not solver replay')
if __name__=='__main__': print(json.dumps(audit(),indent=2))
