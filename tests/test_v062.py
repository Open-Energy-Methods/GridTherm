import copy
import numpy as np
import pytest
from gridtherm.forecast_dispatch import (forecast,pq_flow,plan,replay,Policy,scenarios,initial,TAN,INV,ETA,ZT,RATED_MVA)
from gridtherm.forecast_audit import apparent_upper,certificate,random_audit

def test_apparent_upper_polygon():
    rng=np.random.default_rng(42);p=rng.uniform(0,20,1000);q=rng.uniform(0,20,1000);m=apparent_upper(p,q)
    assert np.all(m>=np.hypot(p,q)-1e-12) and np.all(m<=p+q+1e-12)
    assert np.allclose(apparent_upper(p,0*p),p)

def test_forecast_has_no_future_oracle():
    s=list(scenarios(12))[9];other=copy.deepcopy(s);h=31;end=48
    other.ambient[h+1:]+=1000;other.demand[h+1:]+=1000;other.available[h+1:]=~other.available[h+1:];other.tie[h+1:]=~other.tie[h+1:]
    for x,y in zip(forecast(s,h,end),forecast(other,h,end)):assert np.array_equal(x,y)
    a,d,av,t=forecast(s,h,end);assert a[0]==s.ambient[h] and np.array_equal(d[0],s.demand[h]) and np.all(av==s.available[h])

@pytest.mark.parametrize('p,q',[(5,2),(3,0),(1,4)])
def test_two_bus_analytical_pq(p,q):
    r=pq_flow([p,0],[q,0],[True,False],False);pp=p/RATED_MVA;qq=q/RATED_MVA
    a=1-2*(ZT.real*pp+ZT.imag*qq);v=(a+np.sqrt(a*a-4*abs(ZT)**2*(pp*pp+qq*qq)))/2
    assert r['ok'] and np.isclose(r['v'][0],np.sqrt(v),atol=1e-10)
    assert np.isclose(r['k'][0],np.hypot(pp,qq)/np.sqrt(v),atol=1e-10) and r['balance']<1e-8

@pytest.mark.parametrize('tight',[False,True])
def test_no_island_supply(tight):
    d=np.full((3,2),3.);a=np.full(3,20.);av=np.zeros((3,2),bool);tie=np.zeros(3,bool)
    z=plan(a,d,av,tie,initial(20),np.full(2,4.),np.full(2,5.),19,Policy('x',tight=tight))
    assert np.allclose(z['shed'],d) and np.allclose(z['miss'],5.) and np.allclose(z['soc'],4.)
    for n in ('p','q','flex','ch','dis','qr'):assert np.allclose(z[n],0.)

@pytest.mark.parametrize('reactive',[False,True])
def test_inverter_and_balance(reactive):
    d=np.full((4,2),8.);a=np.full(4,30.);av=np.ones((4,2),bool);tie=np.ones(4,bool)
    z=plan(a,d,av,tie,initial(30),np.full(2,4.),np.full(2,5.),17,Policy('x',reactive=reactive,tight=True))
    assert np.max(np.hypot(z['ch']+z['dis'],z['qr']))<=INV+1e-8
    assert np.max(abs(z['q']+z['qr']-TAN*(d-z['shed']+z['flex'])))<1e-7
    assert np.max(abs(z['p']+z['shed']-d-z['flex']-z['ch']+z['dis']))<1e-7
    if not reactive:assert np.allclose(z['qr'],0.)

def test_random_certificate():
    d=random_audit(5);assert len(d)==80 and not d.physical_violation.any()
    assert d.filter(regex='diff|excess').max().max()<1e-7
    assert np.all(d.new_ratio<=d.old_ratio+1e-12)

def test_rolling_corner_contingency():
    s=list(scenarios(12))[11];s.oil_scale[:]=1.08;s.winding_scale[:]=1.1
    h,d=replay(s,Policy('x',tight=True));assert len(h)==72 and d.solves.iloc[-1]==72
    assert not h.electrical_violation.any() and not h.thermal_violation.any()
    assert h[['p_balance','q_balance','soc_error','island_service','thermal_bound_error','current_bound_error','simultaneous']].to_numpy().max()<1e-6
    assert d.soc_short.max()<1e-6
    assert np.isclose(h.flex_mwh.sum()+d.flex_missed.sum(),30.,atol=1e-6)

def test_identical_lp_fallback(monkeypatch):
    from gridtherm.forecast_dispatch import LP
    def fail(self):raise RuntimeError('synthetic solver status unknown')
    monkeypatch.setattr(LP,'solve',fail)
    with pytest.warns(RuntimeWarning,match='Identical LP solver fallback'):
        z=plan(np.array([20.]),np.array([[3.,3.]]),np.ones((1,2),bool),np.ones(1,bool),initial(20),np.full(2,4.),np.zeros(2),23,Policy('fallback',tight=True))
    assert np.allclose(z['shed'],0.,atol=1e-7) and np.allclose(z['soc'],4.,atol=1e-7)
