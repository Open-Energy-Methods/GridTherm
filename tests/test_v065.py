import numpy as np
import pytest
from gridtherm.cigre_mv import *
from gridtherm.cigre_study import TOPOLOGIES,connected_demand,audit,thermal_step,cap,replay,RADIUS

def test_source_dimensions():
    assert len(LINES)==15 and len(LOADS)==18 and abs(DEMAND.real.sum()-44.74215)<1e-10

def test_stock_voltage_and_balance():
    r=solve(DEMAND);assert r['ok'] and r['balance']<1e-8 and .92<r['vm'][1:].min()<.93

def test_open_stub_charging():
    c=circuit();v=solve(np.zeros(14,complex));assert abs(v['current'][2*(12+2)])>1e-6 and v['current'][2*(12+2)+1]==0

def test_phase_shift():
    v=solve(np.zeros(14,complex))['v'];assert abs(np.angle(v[1],deg=True)+30)<.2

def test_connectivity_restoration():
    assert len(circuit(TOPOLOGIES['T1_open']).ids)==3
    assert len(circuit(TOPOLOGIES['T2_open']).ids)==11
    assert len(circuit(TOPOLOGIES['line_2_open']).ids)==5
    assert len(circuit(TOPOLOGIES['line_2_restore']).ids)==14

def test_disconnected_reject():
    with pytest.raises(ValueError):solve(DEMAND,TOPOLOGIES['blackout'])

def test_blackout_dispatch():
    f,e=dispatch(DEMAND,TOPOLOGIES['blackout']);assert not f.any() and solve(DEMAND*f,TOPOLOGIES['blackout'])['ok']

def test_topology_dispatch():
    for top in TOPOLOGIES.values():
        f,e=dispatch(DEMAND,top,RADIUS);r,bad=check(DEMAND*f,top);assert not bad and e<1e-7 and r['balance']<1e-7

def test_random_certificate():
    d=audit(4);assert len(d)==33 and not d.failed.any() and d.current_error.max()<1e-7 and d.voltage_error.max()<1e-7

def test_thermal_cap():
    s=np.array([80.,15.]);k=cap(s,34.,True,True);assert 0<k<=1.3 and thermal_step(s,k,34.,True)[2]<=110+1e-8

def test_thermal_enclosure():
    from gridtherm.network_dispatch import BASE,steady_rises
    s=np.array([90.,8.]);k=.85;a=20.;end,o,h=thermal_step(s,k,a,True);x,y=steady_rises(k);eq=np.array([a+1.08*x,1.10*y]);v=eq+(s-eq)*np.exp(-np.linspace(0,60,601)[:,None]*BASE.rates()[:2]);assert o>=v[:,0].max()-1e-10 and h>=v.sum(1).max()-1e-10

def test_replay():
    r=replay('hot','T1','thermal_restore');assert len(r)==48 and not any(x['electrical_violation'] or x['thermal_violation'] for x in r)
