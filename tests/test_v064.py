import numpy as np
import pandas as pd
import pytest
from gridtherm import capacity_value as c
from gridtherm import reliability as r

def test_original_trajectory_equivalence():
    a=r.trajectory(7,'shared_weather',200,24);b=c.modified_trajectory(7,False,1,1,200,24)
    for x,y in zip(a,b):assert np.array_equal(x,y)

def test_detached_environment_and_independent_driver():
    a=c.modified_trajectory(11,False,1,1);b=c.modified_trajectory(11,True,1,1)
    for i in [0,1,3,5]:assert np.array_equal(a[i],b[i])
    assert np.any(a[2]!=b[2]);assert np.array_equal(b[2],(1-b[4][:,0])+2*(1-b[4][:,1])+4*(1-b[4][:,2]))

def test_rate_change_preserves_environment():
    a=c.modified_trajectory(11);b=c.modified_trajectory(11,False,2,.5)
    for i in [0,1,3,5]:assert np.array_equal(a[i],b[i])
    assert np.sum(b[4])>=np.sum(a[4])
    with pytest.raises(ValueError):c.modified_trajectory(0,False,0,1)

@pytest.mark.parametrize('x,y,target,inc,expected', [([0,1,2],[1,3,5],4,True,1.5),([0,1,2],[5,3,1],4,False,.5),([0,1],[4,5],3,True,0),([0,1],[1,2],3,True,np.nan),([0,1,2],[3,2,4],3.5,True,1.75)])
def test_crossing(x,y,target,inc,expected):
    assert np.isclose(c.first_crossing(x,y,target,inc),expected,equal_nan=True)

def test_firm_supply_disconnected():
    n=r.WARM+24;tr=(np.full(n,20.),np.full((n,2),5.),np.zeros(n,np.int64),np.zeros(n),np.ones((n,3)),np.arange(n)%24);mat=r.matrices()
    x=c.evaluate(tr,mat,0);y=c.evaluate(tr,mat,0,firm=2);z=c.evaluate(tr,mat,0,delta=2)
    assert x['base_ens']==240 and y['base_ens']==192 and z['base_ens']==288
    assert x['task_ens']==y['task_ens']==z['task_ens']==10
    assert x['violations']==y['violations']==z['violations']==0

def test_replay_preserved_baseline():
    old=pd.read_csv('results/v063/annual.csv');expected=old[(old.year==0)&(old['mode']=='shared_weather')&(old.policy=='thermal_storage_shift')].iloc[0];actual=c.evaluate(r.trajectory(0,'shared_weather'),r.matrices(),4)
    for k in c.FIELDS:assert np.isclose(expected[k],actual[k],rtol=1e-8,atol=1e-10)

def test_paired_bootstrap_and_no_extrapolation():
    rows=[]
    for year in range(5):
        for mw in (0.,1.,2.):rows.append(dict(mode='a',contrast='b',kind='elcc',year=year,mw=mw,eens=year+mw,lole=year+mw,target_eens=year+1.5,target_lole=year+3))
    s,curves=c.capacity_summary(pd.DataFrame(rows),100)
    a=s[s.metric=='eens'].iloc[0];b=s[s.metric=='lole'].iloc[0]
    assert np.allclose([a.estimate_mw,a.bootstrap_lo,a.bootstrap_hi],1.5,atol=1e-14)
    assert b.bootstrap_bracket_fraction==0 and np.isnan(b.estimate_mw)

def test_exact_rate_sensitivity_and_original_benchmark():
    from gridtherm.capacity_refine import exact_rates
    base=exact_rates(1,1);low=exact_rates(.5,1);high=exact_rates(2,1);fast=exact_rates(1,2)
    assert np.isclose(base['exact_eens'],r.exact_network('shared_weather')['eens'])
    assert np.isclose(base['exact_lole'],r.exact_network('shared_weather')['lole'])
    assert low['joint_transformer_down']<base['joint_transformer_down']<high['joint_transformer_down']
    assert fast['exact_eens']<base['exact_eens']
