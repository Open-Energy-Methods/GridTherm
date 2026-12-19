import numpy as np
from gridtherm.cigre_der import *
from gridtherm.cigre_der_audit import signed_audit,stress_export
from gridtherm.cigre_study import TOPOLOGIES

def test_native_nameplates():
    assert np.isclose(PV.sum(),.21) and WIND.sum()==1.5
    assert np.flatnonzero(WIND).tolist()==[6]

def test_signed_sample():
    d=signed_audit(4);assert not d.failed.any() and d.reverse_slack.any()

def test_reverse_flow_stress():
    x=stress_export();assert x.reverse_slack.sum()==4 and x.loc[x.topology=='blackout','used_mw'].iat[0]==0

def test_forecast_causality():
    d,g,t,a,s=inputs('hot','T1');h=27;end=30;x=forecast(d,g,t,a,h,end);d[h+1:]*=2;g[h+1:]=0;a[h+1:]+=30;t[h+1:]=[Topology((False,False))]*(len(t)-h-1);y=forecast(d,g,t,a,h,end)
    for i in (0,1,3):assert np.array_equal(x[i],y[i])
    assert x[2]==y[2] and all(z==t[h] for z in x[2])

def test_forecast_current():
    d,g,t,a,s=inputs('mild','line');x=forecast(d,g,t,a,31,34);assert np.allclose(x[0][0],d[31]) and np.allclose(x[1][0],g[31]) and x[2][0]==t[31] and x[3][0]==a[31]

def test_blackout_no_supply():
    d=np.array([DEMAND]);g=np.array([PV+WIND]);top=TOPOLOGIES['blackout'];s=np.tile([50.,10.],(2,1));p,c,m=optimise(d,g,[top],np.array([20.]),s,np.ones(2),np.full(2,TASK),17,POLICIES[4]);assert not any(p[k].any() for k in ('s','f','g','ch','dis','q','flex','k'));assert np.allclose(p['soc'],1.)

def test_signed_device_balance():
    d,g,t,a,s=inputs('hot','T1');h=28;p,c,m=optimise(d[h:h+3],g[h:h+3],t[h:h+3],a[h:h+3],s,np.ones(2),np.full(2,TASK),h,POLICIES[4]);expected=d[h:h+3]*p['f']-p['g'];expected[:,BUS]+=p['ch']-p['dis']+p['flex']+1j*(TASK_TAN*p['flex']-p['q']);assert np.allclose(p['s'],expected);assert np.all(p['k'][:,0]==0)

def test_storage_energy_and_inverter():
    d,g,t,a,s=inputs('hot','none');h=16;soc=np.full(2,2.);p,c,m=optimise(d[h:h+3],g[h:h+3],t[h:h+3],a[h:h+3],s,soc,np.full(2,TASK),h,POLICIES[4]);assert np.max(abs(np.diff(np.vstack([soc,p['soc']]),axis=0)-ETA*p['ch']+p['dis']/ETA))<1e-8;assert np.max(np.hypot(p['ch']-p['dis'],p['q']))<=SMAX+1e-8;assert not np.any((p['ch']>1e-8)&(p['dis']>1e-8))

def test_task_budget_and_window():
    d,g,t,a,s=inputs('cold','none');p,c,m=optimise(d[7:10],g[7:10],t[7:10],a[7:10],s,np.zeros(2),np.array([.1,.2]),7,POLICIES[4]);assert not p['flex'][0].any();assert np.all(p['flex'].sum(0)<=np.array([.1,.2])+1e-8)

def test_no_resources():
    d,g,t,a,s=inputs('cold','none');p,c,m=optimise(d[:2],g[:2],t[:2],a[:2],s,np.zeros(2),np.full(2,TASK),0,POLICIES[0]);assert not any(p[k].any() for k in ('g','soc','ch','dis','q'));assert p['k'].max()<=1+1e-8

def test_fixed_window():
    d,g,t,a,s=inputs('cold','none');p,c,m=optimise(d[16:19],g[16:19],t[16:19],a[16:19],s,np.zeros(2),np.full(2,TASK),16,POLICIES[2]);assert not p['flex'][0].any() and p['flex'].sum()<=2*TASK+1e-8

def test_invalid_radius():
    import pytest
    with pytest.raises(ValueError):signed_bounds(Topology(),np.zeros(14,complex),.5)
