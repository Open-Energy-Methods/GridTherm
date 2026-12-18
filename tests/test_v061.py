import numpy as np
import pytest
from gridtherm.ac_dispatch import (coefficients,circuit,cert_bounds,dispatch_day,replay,Policy,initial,scenarios,VMIN,VMAX,TIE_I_MAX)
from gridtherm.ac_certificate_audit import fixed_point,random_audit,thermal_corner

@pytest.mark.parametrize('av,tie', [([True,True],True),([True,True],False),([True,False],True),([False,True],True),([True,False],False),([False,False],False)])
def test_fixed_point_certificate(av,tie):
    con,A,L,C,T,U=coefficients(av,tie,.1)
    p=np.array([2.,3.])*con;bounds=cert_bounds(p,av,tie);v,k,_=fixed_point(p,av,tie)
    assert max(A@p)<=.09+1e-12
    assert np.all(abs(v[con]-1)<=.1)
    assert np.all(abs(v[con])>=bounds['voltage_lower'][con]-1e-12)
    assert np.all(k[:2]<=bounds['transformer_upper']+1e-12)
    assert k[2]<=bounds['tie_upper']+1e-12
    assert np.all(abs(v[con])<=U+1e-12)

@pytest.mark.parametrize('r',[.08,.1,.12])
def test_certificate_boundaries(r):
    con,A,L,C,T,U=coefficients([True,True],True,r)
    p=np.array([10.,12.]);p/=max(max(A@p)/(r*(1-r)),max(L@p)/(1-VMIN),max(C[:2]@p)/1.3,max(T@p)/TIE_I_MAX)
    v,k,_=fixed_point(p,[True,True],True)
    assert np.all(abs(v)>=VMIN) and np.all(abs(v)<=VMAX) and max(k[:2])<=1.3 and k[2]<=TIE_I_MAX

def test_complete_isolation():
    d=np.full((24,2),3.);a=np.full(24,20.);av=np.zeros((24,2),bool);tie=np.zeros(24,bool)
    out=dispatch_day(a,d,av,tie,initial(20),np.full(2,4.),Policy('x'))
    assert np.allclose(out['shed'],d) and np.allclose(out['missed'],5.)
    assert np.allclose(out['p'],0) and np.allclose(out['ch'],0) and np.allclose(out['dis'],0)
    assert np.allclose(out['soc'],4.)

def test_replay_worst_case():
    s=list(scenarios(12))[11];s.oil_scale[:]=1.08;s.winding_scale[:]=1.1
    h,d=replay(s,Policy('x'))
    assert not h.electrical_violation.any() and not h.thermal_violation.any()
    assert h.island_service_mwh.max()<1e-7
    assert d[['soc_error','terminal_soc_error','task_error','simultaneous','load_balance_error']].to_numpy().max()<1e-5

def test_random_audit():
    a=random_audit(3);assert len(a)==72 and a.root_ok.all() and not a.constraint_violation.any()
    assert a.filter(regex='excess|diff').max().max()<1e-7
