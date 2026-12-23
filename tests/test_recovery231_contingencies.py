"""Independent checks of the GT-231H descriptive contingency analysis."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'development'/'recovery231'))
from audit_recovery import contingency_episodes


def test_observed_interval_censors_both_edges():
    frame=pd.DataFrame({'h':range(2,5),'ranked':[1,2,3],'refined':[1,1,1],'adaptive':[0,2,3]})
    masks={'transformer_outage':np.array([0,1,1,1,1,1,0],bool),'line_only_outage':np.zeros(7,bool)}
    rows=contingency_episodes(frame,masks,1,'incremental',2)
    assert len(rows)==1 and rows[0]['left_censored'] and rows[0]['right_censored']
    assert rows[0]['ranked_ENS_MWh']==6 and rows[0]['refined_delta_MWh']==-3
    assert rows[0]['observed_hours']==3 and rows[0]['adaptive_shortage_hours']==2


def test_separate_events_reconcile_and_no_censoring():
    frame=pd.DataFrame({'h':range(7),'ranked':[0,2,3,0,4,0,0],'refined':[0,1,2,0,3,0,0],'adaptive':[0,2,2,0,3,0,0]})
    masks={'transformer_outage':np.array([0,1,1,0,1,0,0],bool),'line_only_outage':np.zeros(7,bool)}
    rows=contingency_episodes(frame,masks,1,'cumulative')
    assert len(rows)==2 and sum(x['ranked_ENS_MWh'] for x in rows)==9
    assert sum(x['refined_delta_MWh'] for x in rows)==-3
    assert not any(x['left_censored'] or x['right_censored'] for x in rows)


def test_zero_exposure_emits_no_episodes():
    frame=pd.DataFrame({'h':range(4),'ranked':[0]*4,'refined':[0]*4,'adaptive':[0]*4})
    masks={k:np.zeros(4,bool) for k in ('transformer_outage','line_only_outage')}
    assert contingency_episodes(frame,masks,1,'cumulative')==[]


def test_peak_demand_threshold_and_mask():
    from audit_recovery import peak_demand_tradeoff
    frame=pd.DataFrame({'h':range(4),'ranked':[0.,0.,0.,2.],'refined':[0.,.05,1.,1.],'adaptive':[0.,.01,1.,0.]})
    masks={'demand_top_decile':np.array([0,1,0,1],bool)}
    rows=pd.DataFrame(peak_demand_tradeoff(frame,masks,1,'test'))
    x=rows[(rows['mode']=='refined')&(rows.reference=='ranked')&(rows.threshold_MWh==0.1)].iloc[0]
    assert x.observed_hours==2 and x.both_shortage==1 and x.neither_shortage==1
    assert np.isclose(x.ENS_delta_MWh,-0.95) and x.shortage_hours_delta==0
    y=rows[(rows['mode']=='refined')&(rows.reference=='ranked')&(rows.threshold_MWh==0.01)].iloc[0]
    assert y.mode_only_shortage==1 and y.shortage_hours_delta==1


def test_peak_demand_offset_and_empty_exposure():
    from audit_recovery import peak_demand_tradeoff
    frame=pd.DataFrame({'h':range(2,5),'ranked':[0.,2.,3.],'refined':[1.,1.,0.],'adaptive':[0.,0.,1.]})
    masks={'demand_top_decile':np.array([1,1,0,1,0],bool)}
    rows=pd.DataFrame(peak_demand_tradeoff(frame,masks,1,'test',2));assert (rows.observed_hours==1).all()
    r=rows[(rows['mode']=='refined')&(rows.reference=='ranked')].iloc[0];assert r.ENS_delta_MWh==-1
    masks['demand_top_decile']=np.array([1,1,0,0,0],bool)
    rows=pd.DataFrame(peak_demand_tradeoff(frame,masks,1,'test',2));assert (rows.observed_hours==0).all() and (rows.ENS_delta_MWh==0).all()
