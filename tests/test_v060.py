import numpy as np
import pytest
from gridtherm.network_dispatch import (steady_rises,secants,KNOTS,dispatch_day,initial,scenarios,replay,Policy,RATED_MW,TIE_MW,HOT_MAX,OIL_MAX,ETA)
from gridtherm.network_ac_screen import power_flow,ZT,RATED_MVA,PF

@pytest.mark.parametrize('which',[0,1])
def test_secants_upper_bound(which):
    m,b=secants(steady_rises(KNOTS)[which]);k=np.linspace(0,1.3,10001);upper=np.max(k[:,None]*m+b,axis=1)
    assert np.min(upper-steady_rises(k)[which])>=-1e-10

def test_no_supply():
    a=np.full(24,20.);d=np.full((24,2),3.);out=dispatch_day(a,d,np.zeros((24,2),bool),np.zeros(24,bool),initial(20),np.zeros(2),Policy('x',True,False,False))
    assert np.allclose(out['p'],0) and np.allclose(out['shed'],d) and np.allclose(out['missed'],5.)
    assert np.allclose(out['flex'],0) and np.allclose(out['tie'],0)

def test_small_load_served():
    a=np.full(24,5.);d=np.full((24,2),2.);out=dispatch_day(a,d,np.ones((24,2),bool),np.ones(24,bool),initial(5),np.zeros(2),Policy('x',False,False,False))
    assert out['shed'].sum()+out['missed'].sum()<1e-7
    assert np.allclose(out['flex'][17:22],1)
    assert out['p'].max()<=RATED_MW+1e-7

def test_tie_isolation_and_soc():
    s=list(scenarios(12))[9];h,d=replay(s,Policy('test',True,True,True))
    assert np.max(np.abs(h.loc[~h.available,'transformer_mw']))<1e-7
    assert np.max(np.abs(h.loc[~h.tie_available,'tie_mw']))<1e-7
    assert d[['balance_error','soc_error','terminal_soc_error','flex_error','simultaneous_charge_discharge']].to_numpy().max()<1e-7

def test_envelope_on_hot_case():
    s=list(scenarios(3))[2];s.oil_scale[:]=1.08;s.winding_scale[:]=1.1
    h,d=replay(s,Policy('test',True,True,True,0.,True))
    assert h.hot_peak.max()<=HOT_MAX+1e-7 and h.oil_peak.max()<=OIL_MAX+1e-7
    assert d.planned_slack_Kh.max()<1e-7

@pytest.mark.parametrize('tie',[False,True])
def test_ac_zero_load(tie):
    r=power_flow([0.,0.],[True,True],tie)
    assert r['ok'] and np.allclose(r['voltages'],1.) and np.allclose(r['currents'],0.)

def test_ac_analytical_two_bus():
    p=5./RATED_MVA;q=p*np.tan(np.arccos(PF));z=ZT
    # |Vs|^2=v+2(rP+xQ)+|z|^2|S|^2/v; high-voltage quadratic root
    a=1-2*(z.real*p+z.imag*q);v=(a+np.sqrt(a*a-4*abs(z)**2*(p*p+q*q)))/2
    r=power_flow([5.,0.],[True,False],False)
    assert r['ok'] and np.isclose(r['voltages'][0],np.sqrt(v),atol=1e-10)
    assert np.isclose(r['currents'][0],abs(p+1j*q)/np.sqrt(v),atol=1e-10)
    assert r['power_balance_error_mw']<1e-8

def test_ac_tie_outage():
    r=power_flow([2.,4.],[False,True],True)
    assert r['ok'] and r['currents'][0]==0 and r['currents'][2]>0 and r['power_balance_error_mw']<1e-8
    isolated=power_flow([2.,4.],[False,True],False)
    assert not isolated['ok'] and isolated['island_net_error_mw']==2.

def test_ac_symmetric_load():
    r=power_flow([6.,6.],[True,True],True)
    assert r['ok'] and np.isclose(r['currents'][0],r['currents'][1]) and r['currents'][2]<1e-10
