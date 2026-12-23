"""Matched prefix reliability by exogenous exposure; no annual extrapolation."""
import numpy as np
import pandas as pd
from restore_d import case_inputs
MODES=('ranked','refined','adaptive')


def masks_for(seed):
    demand,_,top,ambient,_,warm=case_inputs('annual','full',seed)
    t=np.array([v.transformers for v in top[warm:]],dtype=bool)
    l=np.array([bool(v.failed_lines) for v in top[warm:]])
    a=np.asarray(ambient[warm:]); d=demand[warm:].real.sum(1)
    return dict(all_hours=np.ones(len(a),dtype=bool),normal=t.all(1)&~l,
        transformer_outage=(~t).any(1),line_only_outage=t.all(1)&l,
        ambient_top_decile=a>=np.quantile(a,.9),demand_top_decile=d>=np.quantile(d,.9))


def summarize(frame,masks,seed,scope,offset=0):
    n=len(frame); assert n>0 and np.array_equal(frame.h,np.arange(offset,offset+n))
    required={'all_hours','normal','transformer_outage','line_only_outage','ambient_top_decile','demand_top_decile'}
    if set(masks)!=required:raise ValueError('incomplete strata')
    if len({len(v) for v in masks.values()})!=1 or any(len(v)<offset+n or v.dtype!=bool for v in masks.values()):raise ValueError('invalid mask extent or type')
    if not masks['all_hours'].all() or not np.all(sum(masks[k].astype(int) for k in ('normal','transformer_outage','line_only_outage'))==1):raise ValueError('invalid partition')
    v=frame[list(MODES)].to_numpy();assert np.isfinite(v).all() and (v>=-1e-10).all()
    rows=[]
    for key,mask in masks.items():
        x=mask[offset:offset+n]; c=int(x.sum())
        for mode in MODES:
            y=frame[mode].to_numpy()[x]; shortage=int((y>1e-6).sum());ens=float(y.sum())
            rows.append(dict(seed=seed,scope=scope,stratum=key,mode=mode,window_start=offset,window_hours=n,
                full_year_stratum_hours=int(mask.sum()),observed_stratum_hours=c,ENS_MWh=ens,shortage_hours=shortage,
                ENS_per_exposed_hour_MWh=ens/c if c else np.nan,shortage_fraction=shortage/c if c else np.nan,
                peak_hourly_ENS_MWh=float(y.max()) if c else np.nan))
    result=pd.DataFrame(rows)
    for _,g in result.groupby('mode'):
        whole=g[g.stratum=='all_hours'].iloc[0];part=g[g.stratum.isin(['normal','transformer_outage','line_only_outage'])]
        assert part.observed_stratum_hours.sum()==whole.observed_stratum_hours and part.shortage_hours.sum()==whole.shortage_hours
        np.testing.assert_allclose(part.ENS_MWh.sum(),whole.ENS_MWh,rtol=0,atol=1e-8)
    return rows


def analyze(seed,frame,previous_hours):
    masks=masks_for(seed)
    return summarize(frame,masks,seed,'cumulative')+summarize(frame.iloc[previous_hours:],masks,seed,'new_interval',previous_hours)
